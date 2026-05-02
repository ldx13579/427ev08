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
from models import MultiHeadAttentionInterpreter, DecisionInterpreter, AttentionOutput
from models.ddpg import TD3Agent, GoalEmbeddingNetwork


@dataclass
class HighLevelGoal:
    action: int
    target_lane: float
    target_speed: float
    overtake_intent: float
    action_name: str
    
    def to_array(self) -> np.ndarray:
        return np.array([
            self.target_lane,
            self.target_speed,
            self.overtake_intent
        ], dtype=np.float32)


class HighLevelPolicyNetwork(nn.Module):
    def __init__(self,
                 state_dim: int = Config.HIGH_LEVEL_STATE_DIM,
                 action_dim: int = Config.HIGH_LEVEL_ACTION_DIM,
                 hidden_dim: int = 256):
        super().__init__()
        
        self.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )
        
        self.value_head = nn.Sequential(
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
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.feature_extractor(state)
        
        action_logits = self.action_head(features)
        value = self.value_head(features)
        goal_params = self.goal_regressor(features)
        
        target_lane = torch.sigmoid(goal_params[:, 0]) * 2.0
        target_speed = torch.sigmoid(goal_params[:, 1]) * Config.NORMALIZE_SPEED_MAX + 5.0
        overtake_intent = torch.sigmoid(goal_params[:, 2])
        
        goals = torch.stack([target_lane, target_speed, overtake_intent], dim=-1)
        
        return action_logits, value, goals


class HierarchicalMetaController(nn.Module):
    def __init__(self,
                 state_dim: int = Config.HIGH_LEVEL_STATE_DIM,
                 high_level_action_dim: int = Config.HIGH_LEVEL_ACTION_DIM,
                 hidden_dim: int = 256,
                 meta_lr: float = Config.MAML_META_LR,
                 adaptation_lr: float = Config.MAML_ADAPTATION_LR,
                 use_attention: bool = True,
                 use_risk_sensitive: bool = True):
        super().__init__()
        
        self.state_dim = state_dim
        self.high_level_action_dim = high_level_action_dim
        self.meta_lr = meta_lr
        self.adaptation_lr = adaptation_lr
        self.use_attention = use_attention
        self.use_risk_sensitive = use_risk_sensitive
        
        self.high_level_policy = HighLevelPolicyNetwork(
            state_dim=state_dim,
            action_dim=high_level_action_dim,
            hidden_dim=hidden_dim
        ).to(Config.DEVICE)
        
        self.target_high_level_policy = copy.deepcopy(self.high_level_policy).to(Config.DEVICE)
        
        if use_attention:
            self.attention_interpreter = MultiHeadAttentionInterpreter(
                state_dim=state_dim
            ).to(Config.DEVICE)
            self.decision_interpreter = DecisionInterpreter(self.attention_interpreter)
        else:
            self.attention_interpreter = None
            self.decision_interpreter = None
        
        self.optimizer = optim.Adam(
            list(self.high_level_policy.parameters()) +
            (list(self.attention_interpreter.parameters()) if use_attention else []),
            lr=meta_lr
        )
        
        self.low_level_agent = TD3Agent(
            state_dim=Config.LOW_LEVEL_STATE_DIM,
            action_dim=Config.LOW_LEVEL_ACTION_DIM,
            use_goal_embedding=True
        )
        
        self.gamma = Config.GAMMA
        self.tau = Config.TAU
        
        self._task_params: Dict[str, nn.Module] = {}
    
    def get_high_level_goal(self,
                              state: np.ndarray,
                              eval_mode: bool = False) -> HighLevelGoal:
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(Config.DEVICE)
        
        with torch.no_grad():
            action_logits, _, goals = self.high_level_policy(state_tensor)
            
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
        
        goal_array = high_level_goal.to_array()
        
        low_level_state = np.concatenate([
            state,
            goal_array
        ])
        
        action = self.low_level_agent.select_action(
            state=state,
            high_level_action=high_level_goal.action,
            target_lane=high_level_goal.target_lane,
            target_speed=high_level_goal.target_speed,
            overtake_intent=high_level_goal.overtake_intent,
            eval_mode=eval_mode
        )
        
        return action
    
    def interpret_decision(self,
                           state: np.ndarray,
                           predicted_action: Optional[int] = None,
                           ego_position: Optional[Tuple[float, float]] = None,
                           other_vehicles: Optional[List] = None,
                           lane_info: Optional[Dict] = None) -> Optional[AttentionOutput]:
        
        if not self.use_attention or self.decision_interpreter is None:
            return None
        
        return self.decision_interpreter.interpret(
            state=state,
            predicted_action=predicted_action,
            ego_position=ego_position,
            other_vehicles=other_vehicles,
            lane_info=lane_info
        )
    
    def update_high_level(self,
                          states: np.ndarray,
                          actions: np.ndarray,
                          rewards: np.ndarray,
                          next_states: np.ndarray,
                          dones: np.ndarray) -> Dict:
        
        states_tensor = torch.FloatTensor(states).to(Config.DEVICE)
        actions_tensor = torch.LongTensor(actions).to(Config.DEVICE)
        rewards_tensor = torch.FloatTensor(rewards).unsqueeze(1).to(Config.DEVICE)
        next_states_tensor = torch.FloatTensor(next_states).to(Config.DEVICE)
        dones_tensor = torch.FloatTensor(dones).unsqueeze(1).to(Config.DEVICE)
        
        with torch.no_grad():
            next_logits, next_values, _ = self.target_high_level_policy(next_states_tensor)
            next_probs = F.softmax(next_logits, dim=-1)
            next_q = next_values + (next_logits - torch.mean(next_logits, dim=-1, keepdim=True))
            next_v = torch.sum(next_probs * next_q, dim=-1, keepdim=True)
            target_v = rewards_tensor + (1 - dones_tensor) * self.gamma * next_v
        
        current_logits, current_values, _ = self.high_level_policy(states_tensor)
        current_q = current_values + (current_logits - torch.mean(current_logits, dim=-1, keepdim=True))
        
        advantage = target_v - current_values
        
        action_probs = F.softmax(current_logits, dim=-1)
        log_probs = F.log_softmax(current_logits, dim=-1)
        action_log_probs = log_probs.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
        
        policy_loss = -(action_log_probs * advantage.detach().squeeze(1)).mean()
        
        value_loss = F.mse_loss(current_values, target_v.detach())
        
        if self.use_risk_sensitive:
            risk_penalty = torch.var(current_q) * 0.1
            total_loss = policy_loss + 0.5 * value_loss + risk_penalty
        else:
            total_loss = policy_loss + 0.5 * value_loss
        
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.high_level_policy.parameters()) +
            (list(self.attention_interpreter.parameters()) if self.use_attention else []),
            1.0
        )
        self.optimizer.step()
        
        for param, target_param in zip(
            self.high_level_policy.parameters(),
            self.target_high_level_policy.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )
        
        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'total_loss': total_loss.item()
        }
    
    def update_low_level(self) -> Dict:
        return self.low_level_agent.train_step()
    
    def store_high_level_transition(self,
                                      state: np.ndarray,
                                      action: int,
                                      reward: float,
                                      next_state: np.ndarray,
                                      done: bool):
        pass
    
    def store_low_level_transition(self,
                                     state: np.ndarray,
                                     action: np.ndarray,
                                     reward: float,
                                     next_state: np.ndarray,
                                     done: bool,
                                     high_level_goal: HighLevelGoal):
        
        self.low_level_agent.store_transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            high_level_action=high_level_goal.action,
            target_lane=high_level_goal.target_lane,
            target_speed=high_level_goal.target_speed,
            overtake_intent=high_level_goal.overtake_intent
        )
    
    def fast_adapt(self,
                    adaptation_batch: Tuple,
                    num_steps: int = Config.MAML_ADAPTATION_STEPS) -> nn.Module:
        
        adapted_policy = copy.deepcopy(self.high_level_policy)
        adapted_policy.train()
        
        states, actions, rewards, next_states, dones = adaptation_batch
        
        states_tensor = torch.FloatTensor(states).to(Config.DEVICE)
        actions_tensor = torch.LongTensor(actions).to(Config.DEVICE)
        rewards_tensor = torch.FloatTensor(rewards).to(Config.DEVICE)
        next_states_tensor = torch.FloatTensor(next_states).to(Config.DEVICE)
        dones_tensor = torch.FloatTensor(dones).to(Config.DEVICE)
        
        for _ in range(num_steps):
            logits, values, _ = adapted_policy(states_tensor)
            q_values = values + (logits - torch.mean(logits, dim=-1, keepdim=True))
            
            action_q = q_values.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
            
            with torch.no_grad():
                next_logits, next_values, _ = self.target_high_level_policy(next_states_tensor)
                next_q = next_values + (next_logits - torch.mean(next_logits, dim=-1, keepdim=True))
                next_v = torch.mean(next_q, dim=-1)
                target = rewards_tensor + (1 - dones_tensor) * self.gamma * next_v
            
            loss = F.mse_loss(action_q, target)
            
            grads = torch.autograd.grad(loss, adapted_policy.parameters(), create_graph=True)
            
            for param, grad in zip(adapted_policy.parameters(), grads):
                if grad is not None:
                    param.data = param.data - self.adaptation_lr * grad
        
        return adapted_policy
    
    def save(self, path: str):
        checkpoint = {
            'high_level_policy_state_dict': self.high_level_policy.state_dict(),
            'target_high_level_policy_state_dict': self.target_high_level_policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict()
        }
        
        if self.use_attention and self.attention_interpreter is not None:
            checkpoint['attention_interpreter_state_dict'] = self.attention_interpreter.state_dict()
        
        torch.save(checkpoint, path)
        print(f"Hierarchical meta-controller saved to {path}")
        
        low_level_path = path.replace('.pth', '_low_level.pth')
        self.low_level_agent.save(low_level_path)
    
    def load(self, path: str):
        checkpoint = torch.load(path, map_location=Config.DEVICE)
        
        self.high_level_policy.load_state_dict(checkpoint['high_level_policy_state_dict'])
        self.target_high_level_policy.load_state_dict(checkpoint['target_high_level_policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.use_attention and 'attention_interpreter_state_dict' in checkpoint:
            if self.attention_interpreter is not None:
                self.attention_interpreter.load_state_dict(checkpoint['attention_interpreter_state_dict'])
        
        print(f"Hierarchical meta-controller loaded from {path}")
        
        low_level_path = path.replace('.pth', '_low_level.pth')
        if os.path.exists(low_level_path):
            self.low_level_agent.load(low_level_path)


class HierarchicalReplayBuffer:
    def __init__(self,
                 high_level_capacity: int = Config.BUFFER_SIZE,
                 low_level_capacity: int = Config.DDPG_BUFFER_SIZE):
        
        self.high_level_buffer = []
        self.high_level_capacity = high_level_capacity
        self.high_level_position = 0
        
        self.low_level_buffer = []
        self.low_level_capacity = low_level_capacity
        self.low_level_position = 0
    
    def push_high_level(self,
                        state: np.ndarray,
                        action: int,
                        reward: float,
                        next_state: np.ndarray,
                        done: bool):
        
        experience = (
            state.copy(),
            action,
            reward,
            next_state.copy(),
            done
        )
        
        if len(self.high_level_buffer) < self.high_level_capacity:
            self.high_level_buffer.append(experience)
        else:
            self.high_level_buffer[self.high_level_position] = experience
        
        self.high_level_position = (self.high_level_position + 1) % self.high_level_capacity
    
    def push_low_level(self,
                       state: np.ndarray,
                       action: np.ndarray,
                       reward: float,
                       next_state: np.ndarray,
                       done: bool,
                       high_level_action: int,
                       target_lane: float,
                       target_speed: float,
                       overtake_intent: float):
        
        experience = (
            state.copy(),
            action.copy(),
            reward,
            next_state.copy(),
            done,
            high_level_action,
            target_lane,
            target_speed,
            overtake_intent
        )
        
        if len(self.low_level_buffer) < self.low_level_capacity:
            self.low_level_buffer.append(experience)
        else:
            self.low_level_buffer[self.low_level_position] = experience
        
        self.low_level_position = (self.low_level_position + 1) % self.low_level_capacity
    
    def sample_high_level(self, batch_size: int = Config.BATCH_SIZE) -> Optional[Tuple]:
        if len(self.high_level_buffer) < batch_size:
            return None
        
        indices = np.random.choice(len(self.high_level_buffer), batch_size, replace=False)
        
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        
        for i in indices:
            exp = self.high_level_buffer[i]
            states.append(exp[0])
            actions.append(exp[1])
            rewards.append(exp[2])
            next_states.append(exp[3])
            dones.append(exp[4])
        
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32)
        )
    
    def sample_low_level(self, batch_size: int = Config.DDPG_BATCH_SIZE) -> Optional[Tuple]:
        if len(self.low_level_buffer) < batch_size:
            return None
        
        indices = np.random.choice(len(self.low_level_buffer), batch_size, replace=False)
        
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        high_level_actions = []
        target_lanes = []
        target_speeds = []
        overtake_intents = []
        
        for i in indices:
            exp = self.low_level_buffer[i]
            states.append(exp[0])
            actions.append(exp[1])
            rewards.append(exp[2])
            next_states.append(exp[3])
            dones.append(exp[4])
            high_level_actions.append(exp[5])
            target_lanes.append(exp[6])
            target_speeds.append(exp[7])
            overtake_intents.append(exp[8])
        
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.float32),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
            np.array(high_level_actions, dtype=np.int64),
            np.array(target_lanes, dtype=np.float32),
            np.array(target_speeds, dtype=np.float32),
            np.array(overtake_intents, dtype=np.float32)
        )
    
    def __len__(self) -> int:
        return max(len(self.high_level_buffer), len(self.low_level_buffer))
