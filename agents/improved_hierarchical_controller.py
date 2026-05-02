import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass
from enum import Enum
import copy
import os

from config import Config, HighLevelAction
from models import (
    MultiHeadAttentionInterpreter,
    DecisionInterpreter,
    AttentionOutput,
    ActorNetwork,
    CriticNetwork,
    GoalEmbeddingNetwork
)
from envs import HighLevelGoal, GoalTrackingMetrics


class ImprovedHighLevelPolicy(nn.Module):
    def __init__(self,
                 state_dim: int = Config.HIGH_LEVEL_STATE_DIM,
                 action_dim: int = Config.HIGH_LEVEL_ACTION_DIM,
                 hidden_dim: int = 256,
                 num_attention_heads: int = Config.ATTENTION_NUM_HEADS):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_attention_heads = num_attention_heads
        
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        self.attention_key = nn.Linear(hidden_dim, hidden_dim)
        self.attention_query = nn.Linear(hidden_dim, hidden_dim)
        self.attention_value = nn.Linear(hidden_dim, hidden_dim)
        
        self.attention_weights = None
        
        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )
        
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.goal_regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def _multi_head_attention(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.shape[0]
        seq_length = 1
        
        K = self.attention_key(x).view(batch_size, seq_length, self.num_attention_heads, -1).transpose(1, 2)
        Q = self.attention_query(x).view(batch_size, seq_length, self.num_attention_heads, -1).transpose(1, 2)
        V = self.attention_value(x).view(batch_size, seq_length, self.num_attention_heads, -1).transpose(1, 2)
        
        d_k = K.size(-1)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
        
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        self.attention_weights = attn_weights
        
        out = torch.matmul(attn_weights, V)
        
        out = out.transpose(1, 2).contiguous().view(batch_size, -1)
        
        return out, attn_weights
    
    def forward(self, state: torch.Tensor, 
                return_attention: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        
        features = self.state_encoder(state)
        
        attended_features, attn_weights = self._multi_head_attention(features)
        
        features = features + attended_features
        
        action_logits = self.actor_head(features)
        value = self.critic_head(features)
        
        goal_params = self.goal_regressor(features)
        target_lane = torch.sigmoid(goal_params[:, 0]) * 2.0
        target_speed = torch.sigmoid(goal_params[:, 1]) * Config.NORMALIZE_SPEED_MAX + 5.0
        overtake_intent = torch.sigmoid(goal_params[:, 2])
        goals = torch.stack([target_lane, target_speed, overtake_intent], dim=-1)
        
        if return_attention:
            return action_logits, value, goals, attn_weights
        else:
            return action_logits, value, goals, None
    
    def get_attention_weights(self) -> Optional[torch.Tensor]:
        return self.attention_weights


class ImprovedLowLevelActor(nn.Module):
    def __init__(self,
                 state_dim: int = Config.LOW_LEVEL_STATE_DIM,
                 action_dim: int = Config.LOW_LEVEL_ACTION_DIM,
                 hidden_dim: int = 256):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
            nn.Tanh()
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, state: torch.Tensor, goal_embedding: Optional[torch.Tensor] = None) -> torch.Tensor:
        if goal_embedding is not None:
            x = torch.cat([state, goal_embedding], dim=-1)
        else:
            x = state
        
        return self.network(x)


class ImprovedLowLevelCritic(nn.Module):
    def __init__(self,
                 state_dim: int = Config.LOW_LEVEL_STATE_DIM,
                 action_dim: int = Config.LOW_LEVEL_ACTION_DIM,
                 hidden_dim: int = 256):
        super().__init__()
        
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([state, action], dim=-1)
        q1 = self.q1(sa)
        q2 = self.q2(sa)
        return q1, q2
    
    def Q1(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa)


@dataclass
class HierarchicalTrainingInfo:
    high_level_policy_loss: float
    high_level_value_loss: float
    high_level_attention_loss: float
    low_level_actor_loss: float
    low_level_critic_loss: float
    meta_gradient_loss: Optional[float]


class ImprovedHierarchicalController(nn.Module):
    def __init__(self,
                 state_dim: int = Config.HIGH_LEVEL_STATE_DIM,
                 high_level_action_dim: int = Config.HIGH_LEVEL_ACTION_DIM,
                 low_level_state_dim: int = Config.LOW_LEVEL_STATE_DIM,
                 low_level_action_dim: int = Config.LOW_LEVEL_ACTION_DIM,
                 hidden_dim: int = 256,
                 use_attention: bool = True,
                 use_risk_sensitive: bool = True,
                 use_maml: bool = True):
        super().__init__()
        
        self.use_attention = use_attention
        self.use_risk_sensitive = use_risk_sensitive
        self.use_maml = use_maml
        
        self.high_level_policy = ImprovedHighLevelPolicy(
            state_dim=state_dim,
            action_dim=high_level_action_dim,
            hidden_dim=hidden_dim
        ).to(Config.DEVICE)
        
        self.high_level_target = copy.deepcopy(self.high_level_policy).to(Config.DEVICE)
        
        self.low_level_actor = ImprovedLowLevelActor(
            state_dim=low_level_state_dim,
            action_dim=low_level_action_dim,
            hidden_dim=hidden_dim
        ).to(Config.DEVICE)
        
        self.low_level_actor_target = copy.deepcopy(self.low_level_actor).to(Config.DEVICE)
        
        self.low_level_critic = ImprovedLowLevelCritic(
            state_dim=low_level_state_dim,
            action_dim=low_level_action_dim,
            hidden_dim=hidden_dim
        ).to(Config.DEVICE)
        
        self.low_level_critic_target = copy.deepcopy(self.low_level_critic).to(Config.DEVICE)
        
        self.goal_embedder = GoalEmbeddingNetwork().to(Config.DEVICE)
        
        self.high_level_optimizer = optim.Adam(
            self.high_level_policy.parameters(),
            lr=Config.HIERARCHICAL_META_LR
        )
        
        self.low_level_actor_optimizer = optim.Adam(
            list(self.low_level_actor.parameters()) + list(self.goal_embedder.parameters()),
            lr=Config.DDPG_ACTOR_LR
        )
        
        self.low_level_critic_optimizer = optim.Adam(
            self.low_level_critic.parameters(),
            lr=Config.DDPG_CRITIC_LR
        )
        
        self.gamma = Config.GAMMA
        self.tau = Config.DDPG_TAU
        
        if use_attention:
            self.attention_interpreter = MultiHeadAttentionInterpreter(
                state_dim=state_dim
            ).to(Config.DEVICE)
            self.decision_interpreter = DecisionInterpreter(self.attention_interpreter)
        else:
            self.attention_interpreter = None
            self.decision_interpreter = None
        
        self._task_adapted_policies: Dict[str, ImprovedHighLevelPolicy] = {}
        
        self.total_steps = 0
        self.low_level_updates = 0
    
    def get_high_level_goal(self,
                              state: np.ndarray,
                              eval_mode: bool = False) -> HighLevelGoal:
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(Config.DEVICE)
        
        with torch.no_grad():
            action_logits, _, goals, attn_weights = self.high_level_policy(state_tensor)
            
            if eval_mode:
                action = torch.argmax(action_logits, dim=1).item()
            else:
                action_probs = F.softmax(action_logits, dim=-1)
                action = torch.multinomial(action_probs, 1).item()
            
            goal_np = goals.cpu().numpy()[0]
            target_lane = float(np.clip(goal_np[0], 0.0, 2.0))
            target_speed = float(goal_np[1])
            overtake_intent = float(goal_np[2])
        
        action_names = ['LANE_KEEP', 'CHANGE_LEFT', 'CHANGE_RIGHT', 'PREPARE_OVERTAKE', 'OVERTAKE']
        
        if action == 1:
            target_lane = max(0.0, target_lane - 1.0)
        elif action == 2:
            target_lane = min(2.0, target_lane + 1.0)
        elif action >= 3:
            overtake_intent = 1.0
        
        return HighLevelGoal(
            action=action,
            target_lane=target_lane,
            target_speed=target_speed,
            overtake_intent=overtake_intent,
            action_name=action_names[action]
        )
    
    def get_low_level_action(self,
                               state: np.ndarray,
                               high_level_goal: HighLevelGoal,
                               eval_mode: bool = False) -> np.ndarray:
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(Config.DEVICE)
        
        with torch.no_grad():
            hl_action = torch.LongTensor([high_level_goal.action]).to(Config.DEVICE)
            t_lane = torch.FloatTensor([high_level_goal.target_lane]).to(Config.DEVICE)
            t_speed = torch.FloatTensor([high_level_goal.target_speed]).to(Config.DEVICE)
            o_intent = torch.FloatTensor([high_level_goal.overtake_intent]).to(Config.DEVICE)
            
            goal_embedding = self.goal_embedder(hl_action, t_lane, t_speed, o_intent)
            
            action = self.low_level_actor(state_tensor, goal_embedding).cpu().numpy()[0]
        
        if not eval_mode:
            noise = np.random.normal(0, Config.DDPG_EXPLORATION_NOISE, size=len(action))
            action = action + noise
            action[0] = np.clip(action[0], Config.STEERING_MIN / Config.STEERING_MAX, 
                                 Config.STEERING_MAX / Config.STEERING_MAX)
            action[1] = np.clip(action[1], Config.ACCELERATION_MIN / Config.ACCELERATION_MAX,
                                 Config.ACCELERATION_MAX / Config.ACCELERATION_MAX)
        
        steering = action[0] * Config.STEERING_MAX
        acceleration = action[1] * Config.ACCELERATION_MAX
        
        return np.array([steering, acceleration], dtype=np.float32)
    
    def _compute_attention_regularization(self,
                                            attn_weights: torch.Tensor,
                                            state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        
        if attn_weights is None:
            return torch.tensor(0.0, device=Config.DEVICE), torch.tensor(0.0, device=Config.DEVICE)
        
        attention_entropy = -torch.sum(attn_weights * torch.log(attn_weights + 1e-8), dim=(-1, -2))
        attention_entropy = torch.mean(attention_entropy)
        
        sparsity_penalty = torch.mean(attn_weights ** 2)
        
        entropy_loss = Config.ATTENTION_ENTROPY_WEIGHT * attention_entropy
        sparsity_loss = Config.ATTENTION_REGULARIZATION_WEIGHT * sparsity_penalty
        
        return entropy_loss, sparsity_loss
    
    def _compute_advantage(self,
                            values: torch.Tensor,
                            rewards: torch.Tensor,
                            next_values: torch.Tensor,
                            dones: torch.Tensor,
                            gamma: float = Config.GAMMA) -> Tuple[torch.Tensor, torch.Tensor]:
        
        returns = rewards + (1 - dones) * gamma * next_values
        
        advantages = returns - values
        
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages, returns
    
    def update_high_level(self,
                          states: np.ndarray,
                          actions: np.ndarray,
                          rewards: np.ndarray,
                          next_states: np.ndarray,
                          dones: np.ndarray,
                          attn_weights_list: Optional[List[torch.Tensor]] = None) -> Dict:
        
        states_tensor = torch.FloatTensor(states).to(Config.DEVICE)
        actions_tensor = torch.LongTensor(actions).to(Config.DEVICE)
        rewards_tensor = torch.FloatTensor(rewards).unsqueeze(1).to(Config.DEVICE)
        next_states_tensor = torch.FloatTensor(next_states).to(Config.DEVICE)
        dones_tensor = torch.FloatTensor(dones).unsqueeze(1).to(Config.DEVICE)
        
        action_logits, values, goals, attn_weights = self.high_level_policy(states_tensor)
        
        with torch.no_grad():
            next_logits, next_values, _, _ = self.high_level_target(next_states_tensor)
            next_action_probs = F.softmax(next_logits, dim=-1)
            next_v = torch.sum(next_action_probs * F.softmax(next_logits, dim=-1), dim=-1, keepdim=True)
        
        advantages, returns = self._compute_advantage(
            values, rewards_tensor, next_values, dones_tensor
        )
        
        action_log_probs = F.log_softmax(action_logits, dim=-1)
        selected_log_probs = action_log_probs.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
        
        policy_loss = -(selected_log_probs * advantages.detach().squeeze(1)).mean()
        
        value_loss = F.mse_loss(values, returns.detach())
        
        entropy_loss = torch.tensor(0.0, device=Config.DEVICE)
        sparsity_loss = torch.tensor(0.0, device=Config.DEVICE)
        
        if self.use_attention and attn_weights is not None:
            entropy_loss, sparsity_loss = self._compute_attention_regularization(
                attn_weights, states_tensor
            )
        
        total_loss = policy_loss + 0.5 * value_loss + entropy_loss + sparsity_loss
        
        if self.use_risk_sensitive:
            if attn_weights is not None:
                risk_penalty = torch.var(values) * Config.RISK_SENSITIVE_COEFFICIENT
                total_loss = total_loss + risk_penalty
        
        self.high_level_optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.high_level_policy.parameters(), 1.0)
        self.high_level_optimizer.step()
        
        self._soft_update_high_level_target()
        
        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy_loss': entropy_loss.item() if isinstance(entropy_loss, float) else entropy_loss.item(),
            'sparsity_loss': sparsity_loss.item() if isinstance(sparsity_loss, float) else sparsity_loss.item(),
            'total_loss': total_loss.item()
        }
    
    def _soft_update_high_level_target(self):
        for target_param, param in zip(
            self.high_level_target.parameters(),
            self.high_level_policy.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )
    
    def update_low_level(self,
                         states: np.ndarray,
                         actions: np.ndarray,
                         rewards: np.ndarray,
                         next_states: np.ndarray,
                         dones: np.ndarray,
                         high_level_goals: Optional[List[HighLevelGoal]] = None) -> Dict:
        
        states_tensor = torch.FloatTensor(states).to(Config.DEVICE)
        actions_tensor = torch.FloatTensor(actions).to(Config.DEVICE)
        rewards_tensor = torch.FloatTensor(rewards).unsqueeze(1).to(Config.DEVICE)
        next_states_tensor = torch.FloatTensor(next_states).to(Config.DEVICE)
        dones_tensor = torch.FloatTensor(dones).unsqueeze(1).to(Config.DEVICE)
        
        goal_embeddings = None
        if high_level_goals is not None and len(high_level_goals) > 0:
            with torch.no_grad():
                hl_actions = torch.LongTensor([g.action for g in high_level_goals]).to(Config.DEVICE)
                t_lanes = torch.FloatTensor([g.target_lane for g in high_level_goals]).to(Config.DEVICE)
                t_speeds = torch.FloatTensor([g.target_speed for g in high_level_goals]).to(Config.DEVICE)
                o_intents = torch.FloatTensor([g.overtake_intent for g in high_level_goals]).to(Config.DEVICE)
                
                goal_embeddings = self.goal_embedder(hl_actions, t_lanes, t_speeds, o_intents)
        
        with torch.no_grad():
            if goal_embeddings is not None:
                next_actions = self.low_level_actor_target(next_states_tensor, goal_embeddings)
            else:
                next_actions = self.low_level_actor_target(next_states_tensor)
            
            noise = torch.randn_like(next_actions) * Config.DDPG_TARGET_NOISE
            noise = noise.clamp(-Config.DDPG_NOISE_CLIP, Config.DDPG_NOISE_CLIP)
            next_actions = (next_actions + noise).clamp(-1.0, 1.0)
            
            target_q1, target_q2 = self.low_level_critic_target(next_states_tensor, next_actions)
            target_q = torch.min(target_q1, target_q2)
            target_q = rewards_tensor + (1 - dones_tensor) * self.gamma * target_q
        
        current_q1, current_q2 = self.low_level_critic(states_tensor, actions_tensor)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        
        self.low_level_critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.low_level_critic.parameters(), 1.0)
        self.low_level_critic_optimizer.step()
        
        self.low_level_updates += 1
        actor_loss = torch.tensor(0.0, device=Config.DEVICE)
        
        if self.low_level_updates % Config.DDPG_POLICY_DELAY == 0:
            if goal_embeddings is not None:
                actor_actions = self.low_level_actor(states_tensor, goal_embeddings)
            else:
                actor_actions = self.low_level_actor(states_tensor)
            
            actor_loss = -self.low_level_critic.Q1(states_tensor, actor_actions).mean()
            
            self.low_level_actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.low_level_actor.parameters()) + list(self.goal_embedder.parameters()),
                1.0
            )
            self.low_level_actor_optimizer.step()
            
            self._soft_update_low_level_targets()
        
        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item() if self.low_level_updates % Config.DDPG_POLICY_DELAY == 0 else None
        }
    
    def _soft_update_low_level_targets(self):
        for target_param, param in zip(
            self.low_level_actor_target.parameters(),
            self.low_level_actor.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )
        
        for target_param, param in zip(
            self.low_level_critic_target.parameters(),
            self.low_level_critic.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )
    
    def fast_adapt(self,
                    adaptation_batch: Tuple,
                    num_steps: int = Config.HIERARCHICAL_INNER_LOOP_STEPS) -> ImprovedHighLevelPolicy:
        
        if not self.use_maml:
            return self.high_level_policy
        
        adapted_policy = copy.deepcopy(self.high_level_policy)
        adapted_policy.train()
        
        states, actions, rewards, next_states, dones = adaptation_batch
        
        states_tensor = torch.FloatTensor(states).to(Config.DEVICE)
        actions_tensor = torch.LongTensor(actions).to(Config.DEVICE)
        rewards_tensor = torch.FloatTensor(rewards).to(Config.DEVICE)
        next_states_tensor = torch.FloatTensor(next_states).to(Config.DEVICE)
        dones_tensor = torch.FloatTensor(dones).to(Config.DEVICE)
        
        original_params = list(adapted_policy.parameters())
        
        for step in range(num_steps):
            action_logits, values, goals, attn_weights = adapted_policy(states_tensor)
            
            with torch.no_grad():
                next_logits, next_values, _, _ = self.high_level_target(next_states_tensor)
                next_v = torch.max(next_logits, dim=-1, keepdim=True)[0]
            
            returns = rewards_tensor.unsqueeze(1) + (1 - dones_tensor.unsqueeze(1)) * self.gamma * next_values
            
            action_log_probs = F.log_softmax(action_logits, dim=-1)
            selected_log_probs = action_log_probs.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
            
            advantages = returns - values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
            policy_loss = -(selected_log_probs * advantages.detach().squeeze(1)).mean()
            value_loss = F.mse_loss(values, returns.detach())
            
            loss = policy_loss + 0.5 * value_loss
            
            grads = torch.autograd.grad(loss, adapted_policy.parameters(), create_graph=True)
            
            for param, grad in zip(adapted_policy.parameters(), grads):
                if grad is not None:
                    param.data = param.data - Config.HIERARCHICAL_ADAPTATION_LR * grad
        
        return adapted_policy
    
    def meta_update(self,
                    support_batches: List[Tuple],
                    query_batches: List[Tuple]) -> Dict:
        
        if not self.use_maml or len(support_batches) == 0:
            return {}
        
        total_meta_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        
        for support_batch, query_batch in zip(support_batches, query_batches):
            adapted_policy = self.fast_adapt(support_batch, num_steps=Config.HIERARCHICAL_INNER_LOOP_STEPS)
            
            states, actions, rewards, next_states, dones = query_batch
            
            states_tensor = torch.FloatTensor(states).to(Config.DEVICE)
            actions_tensor = torch.LongTensor(actions).to(Config.DEVICE)
            rewards_tensor = torch.FloatTensor(rewards).to(Config.DEVICE)
            next_states_tensor = torch.FloatTensor(next_states).to(Config.DEVICE)
            dones_tensor = torch.FloatTensor(dones).to(Config.DEVICE)
            
            action_logits, values, goals, attn_weights = adapted_policy(states_tensor)
            
            with torch.no_grad():
                next_logits, next_values, _, _ = self.high_level_target(next_states_tensor)
            
            returns = rewards_tensor.unsqueeze(1) + (1 - dones_tensor.unsqueeze(1)) * self.gamma * next_values
            
            action_log_probs = F.log_softmax(action_logits, dim=-1)
            selected_log_probs = action_log_probs.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
            
            advantages = returns - values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
            policy_loss = -(selected_log_probs * advantages.detach().squeeze(1)).mean()
            value_loss = F.mse_loss(values, returns.detach())
            
            meta_loss = policy_loss + 0.5 * value_loss
            
            total_meta_loss = total_meta_loss + meta_loss
            total_policy_loss = total_policy_loss + policy_loss
            total_value_loss = total_value_loss + value_loss
        
        avg_meta_loss = total_meta_loss / len(support_batches)
        
        self.high_level_optimizer.zero_grad()
        avg_meta_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.high_level_policy.parameters(), 1.0)
        self.high_level_optimizer.step()
        
        return {
            'meta_loss': avg_meta_loss.item(),
            'avg_policy_loss': total_policy_loss.item() / len(support_batches),
            'avg_value_loss': total_value_loss.item() / len(support_batches)
        }
    
    def interpret_decision(self,
                           state: np.ndarray,
                           predicted_action: Optional[int] = None,
                           ego_position: Optional[Tuple[float, float]] = None,
                           other_vehicles: Optional[List] = None) -> Optional[AttentionOutput]:
        
        if not self.use_attention or self.decision_interpreter is None:
            return None
        
        return self.decision_interpreter.interpret(
            state=state,
            predicted_action=predicted_action,
            ego_position=ego_position,
            other_vehicles=other_vehicles
        )
    
    def save(self, path: str):
        checkpoint = {
            'high_level_policy_state_dict': self.high_level_policy.state_dict(),
            'high_level_target_state_dict': self.high_level_target.state_dict(),
            'high_level_optimizer_state_dict': self.high_level_optimizer.state_dict(),
            'low_level_actor_state_dict': self.low_level_actor.state_dict(),
            'low_level_actor_target_state_dict': self.low_level_actor_target.state_dict(),
            'low_level_actor_optimizer_state_dict': self.low_level_actor_optimizer.state_dict(),
            'low_level_critic_state_dict': self.low_level_critic.state_dict(),
            'low_level_critic_target_state_dict': self.low_level_critic_target.state_dict(),
            'low_level_critic_optimizer_state_dict': self.low_level_critic_optimizer.state_dict(),
            'goal_embedder_state_dict': self.goal_embedder.state_dict(),
            'total_steps': self.total_steps,
            'low_level_updates': self.low_level_updates
        }
        
        if self.use_attention and self.attention_interpreter is not None:
            checkpoint['attention_interpreter_state_dict'] = self.attention_interpreter.state_dict()
        
        torch.save(checkpoint, path)
        print(f"Improved hierarchical controller saved to {path}")
    
    def load(self, path: str):
        checkpoint = torch.load(path, map_location=Config.DEVICE)
        
        self.high_level_policy.load_state_dict(checkpoint['high_level_policy_state_dict'])
        self.high_level_target.load_state_dict(checkpoint['high_level_target_state_dict'])
        self.high_level_optimizer.load_state_dict(checkpoint['high_level_optimizer_state_dict'])
        
        self.low_level_actor.load_state_dict(checkpoint['low_level_actor_state_dict'])
        self.low_level_actor_target.load_state_dict(checkpoint['low_level_actor_target_state_dict'])
        self.low_level_actor_optimizer.load_state_dict(checkpoint['low_level_actor_optimizer_state_dict'])
        
        self.low_level_critic.load_state_dict(checkpoint['low_level_critic_state_dict'])
        self.low_level_critic_target.load_state_dict(checkpoint['low_level_critic_target_state_dict'])
        self.low_level_critic_optimizer.load_state_dict(checkpoint['low_level_critic_optimizer_state_dict'])
        
        self.goal_embedder.load_state_dict(checkpoint['goal_embedder_state_dict'])
        
        if self.use_attention and 'attention_interpreter_state_dict' in checkpoint:
            if self.attention_interpreter is not None:
                self.attention_interpreter.load_state_dict(checkpoint['attention_interpreter_state_dict'])
        
        self.total_steps = checkpoint.get('total_steps', 0)
        self.low_level_updates = checkpoint.get('low_level_updates', 0)
        
        print(f"Improved hierarchical controller loaded from {path}")
