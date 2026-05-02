import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass
import copy

from config import Config


@dataclass
class DDPGHyperparameters:
    actor_lr: float = Config.DDPG_ACTOR_LR
    critic_lr: float = Config.DDPG_CRITIC_LR
    tau: float = Config.DDPG_TAU
    gamma: float = Config.DDPG_GAMMA
    buffer_size: int = Config.DDPG_BUFFER_SIZE
    batch_size: int = Config.DDPG_BATCH_SIZE
    policy_delay: int = Config.DDPG_POLICY_DELAY
    target_noise: float = Config.DDPG_TARGET_NOISE
    noise_clip: float = Config.DDPG_NOISE_CLIP
    exploration_noise: float = Config.DDPG_EXPLORATION_NOISE


class ActorNetwork(nn.Module):
    def __init__(self,
                 state_dim: int = Config.LOW_LEVEL_STATE_DIM,
                 action_dim: int = Config.LOW_LEVEL_ACTION_DIM,
                 hidden_dim: int = 256,
                 action_limit: float = 1.0):
        super().__init__()
        
        self.action_limit = action_limit
        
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
        
        return self.network(x) * self.action_limit


class CriticNetwork(nn.Module):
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


class GoalEmbeddingNetwork(nn.Module):
    def __init__(self,
                 high_level_action_dim: int = Config.HIGH_LEVEL_ACTION_DIM,
                 embedding_dim: int = 32):
        super().__init__()
        
        self.embedding = nn.Embedding(high_level_action_dim, embedding_dim)
        
        self.goal_processor = nn.Sequential(
            nn.Linear(4 + embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
    
    def forward(self,
                high_level_action: torch.Tensor,
                target_lane: torch.Tensor,
                target_speed: torch.Tensor,
                overtake_intent: torch.Tensor) -> torch.Tensor:
        action_embedding = self.embedding(high_level_action)
        
        goal_features = torch.cat([
            target_lane.unsqueeze(-1),
            target_speed.unsqueeze(-1),
            overtake_intent.unsqueeze(-1),
            action_embedding
        ], dim=-1)
        
        return self.goal_processor(goal_features)


class DDPGReplayBuffer:
    def __init__(self, capacity: int = Config.DDPG_BUFFER_SIZE):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self,
             state: np.ndarray,
             action: np.ndarray,
             reward: float,
             next_state: np.ndarray,
             done: bool,
             goal_embedding: Optional[np.ndarray] = None):
        
        experience = (
            state.copy() if isinstance(state, np.ndarray) else state,
            action.copy() if isinstance(action, np.ndarray) else action,
            reward,
            next_state.copy() if isinstance(next_state, np.ndarray) else next_state,
            done,
            goal_embedding.copy() if goal_embedding is not None else None
        )
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience
        
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int = Config.DDPG_BATCH_SIZE) -> Tuple:
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        goal_embeddings = []
        
        for i in indices:
            exp = self.buffer[i]
            states.append(exp[0])
            actions.append(exp[1])
            rewards.append(exp[2])
            next_states.append(exp[3])
            dones.append(exp[4])
            goal_embeddings.append(exp[5])
        
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.float32)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.float32)
        
        has_goal = any(g is not None for g in goal_embeddings)
        if has_goal:
            goal_embeddings = np.array(
                [g if g is not None else np.zeros(32) for g in goal_embeddings],
                dtype=np.float32
            )
        else:
            goal_embeddings = None
        
        return states, actions, rewards, next_states, dones, goal_embeddings
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def is_ready(self, batch_size: int = Config.DDPG_BATCH_SIZE) -> bool:
        return len(self.buffer) >= batch_size


class TD3Agent:
    def __init__(self,
                 state_dim: int = Config.LOW_LEVEL_STATE_DIM,
                 action_dim: int = Config.LOW_LEVEL_ACTION_DIM,
                 hidden_dim: int = 256,
                 hp: Optional[DDPGHyperparameters] = None,
                 use_goal_embedding: bool = True):
        
        self.hp = hp if hp is not None else DDPGHyperparameters()
        self.use_goal_embedding = use_goal_embedding
        self.action_dim = action_dim
        self.state_dim = state_dim
        
        if use_goal_embedding:
            self.goal_embedder = GoalEmbeddingNetwork().to(Config.DEVICE)
            self.actor_input_dim = state_dim + 32
            self.critic_input_dim = state_dim
        else:
            self.actor_input_dim = state_dim
            self.critic_input_dim = state_dim
        
        self.actor = ActorNetwork(
            state_dim=state_dim + (32 if use_goal_embedding else 0),
            action_dim=action_dim,
            hidden_dim=hidden_dim
        ).to(Config.DEVICE)
        
        self.actor_target = copy.deepcopy(self.actor).to(Config.DEVICE)
        self.actor_optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + (list(self.goal_embedder.parameters()) if use_goal_embedding else []),
            lr=self.hp.actor_lr
        )
        
        self.critic = CriticNetwork(
            state_dim=self.critic_input_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim
        ).to(Config.DEVICE)
        
        self.critic_target = copy.deepcopy(self.critic).to(Config.DEVICE)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=self.hp.critic_lr
        )
        
        self.replay_buffer = DDPGReplayBuffer(self.hp.buffer_size)
        
        self.total_it = 0
        self.episodes = 0
    
    def select_action(self,
                      state: np.ndarray,
                      high_level_action: Optional[int] = None,
                      target_lane: Optional[float] = None,
                      target_speed: Optional[float] = None,
                      overtake_intent: Optional[float] = None,
                      eval_mode: bool = False) -> np.ndarray:
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(Config.DEVICE)
        
        with torch.no_grad():
            if self.use_goal_embedding and high_level_action is not None:
                hl_action = torch.LongTensor([high_level_action]).to(Config.DEVICE)
                t_lane = torch.FloatTensor([target_lane if target_lane is not None else 1.0]).to(Config.DEVICE)
                t_speed = torch.FloatTensor([target_speed if target_speed is not None else 20.0]).to(Config.DEVICE)
                o_intent = torch.FloatTensor([overtake_intent if overtake_intent is not None else 0.0]).to(Config.DEVICE)
                
                goal_embedding = self.goal_embedder(hl_action, t_lane, t_speed, o_intent)
                action = self.actor(state_tensor, goal_embedding).cpu().numpy()[0]
            else:
                action = self.actor(state_tensor).cpu().numpy()[0]
        
        if not eval_mode:
            noise = np.random.normal(0, self.hp.exploration_noise, size=self.action_dim)
            action = action + noise
            action = np.clip(action, -1.0, 1.0)
        
        return action
    
    def train_step(self) -> Dict:
        if not self.replay_buffer.is_ready(self.hp.batch_size):
            return {}
        
        self.total_it += 1
        
        states, actions, rewards, next_states, dones, goal_embeddings = self.replay_buffer.sample(
            self.hp.batch_size
        )
        
        state_tensor = torch.FloatTensor(states).to(Config.DEVICE)
        action_tensor = torch.FloatTensor(actions).to(Config.DEVICE)
        reward_tensor = torch.FloatTensor(rewards).unsqueeze(1).to(Config.DEVICE)
        next_state_tensor = torch.FloatTensor(next_states).to(Config.DEVICE)
        done_tensor = torch.FloatTensor(dones).unsqueeze(1).to(Config.DEVICE)
        
        if goal_embeddings is not None:
            goal_embedding_tensor = torch.FloatTensor(goal_embeddings).to(Config.DEVICE)
        else:
            goal_embedding_tensor = None
        
        with torch.no_grad():
            if self.use_goal_embedding and goal_embedding_tensor is not None:
                next_action = self.actor_target(next_state_tensor, goal_embedding_tensor)
            else:
                next_action = self.actor_target(next_state_tensor)
            
            noise = torch.randn_like(next_action) * self.hp.target_noise
            noise = noise.clamp(-self.hp.noise_clip, self.hp.noise_clip)
            next_action = (next_action + noise).clamp(-1.0, 1.0)
            
            target_q1, target_q2 = self.critic_target(next_state_tensor, next_action)
            target_q = torch.min(target_q1, target_q2)
            target_q = reward_tensor + (1 - done_tensor) * self.hp.gamma * target_q
        
        current_q1, current_q2 = self.critic(state_tensor, action_tensor)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        
        actor_loss = torch.tensor(0.0, device=Config.DEVICE)
        
        if self.total_it % self.hp.policy_delay == 0:
            if self.use_goal_embedding and goal_embedding_tensor is not None:
                actor_action = self.actor(state_tensor, goal_embedding_tensor)
            else:
                actor_action = self.actor(state_tensor)
            
            actor_loss = -self.critic.Q1(state_tensor, actor_action).mean()
            
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.actor.parameters()) + (list(self.goal_embedder.parameters()) if self.use_goal_embedding else []),
                1.0
            )
            self.actor_optimizer.step()
            
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.hp.tau * param.data + (1 - self.hp.tau) * target_param.data)
            
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.hp.tau * param.data + (1 - self.hp.tau) * target_param.data)
        
        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item() if self.total_it % self.hp.policy_delay == 0 else None
        }
    
    def store_transition(self,
                          state: np.ndarray,
                          action: np.ndarray,
                          reward: float,
                          next_state: np.ndarray,
                          done: bool,
                          high_level_action: Optional[int] = None,
                          target_lane: Optional[float] = None,
                          target_speed: Optional[float] = None,
                          overtake_intent: Optional[float] = None):
        
        goal_embedding = None
        if self.use_goal_embedding and high_level_action is not None:
            with torch.no_grad():
                hl_action = torch.LongTensor([high_level_action]).to(Config.DEVICE)
                t_lane = torch.FloatTensor([target_lane if target_lane is not None else 1.0]).to(Config.DEVICE)
                t_speed = torch.FloatTensor([target_speed if target_speed is not None else 20.0]).to(Config.DEVICE)
                o_intent = torch.FloatTensor([overtake_intent if overtake_intent is not None else 0.0]).to(Config.DEVICE)
                
                goal_embedding = self.goal_embedder(hl_action, t_lane, t_speed, o_intent).cpu().numpy()[0]
        
        self.replay_buffer.push(state, action, reward, next_state, done, goal_embedding)
    
    def save(self, path: str):
        checkpoint = {
            'actor_state_dict': self.actor.state_dict(),
            'actor_target_state_dict': self.actor_target.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'critic_target_state_dict': self.critic_target.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'total_it': self.total_it,
            'episodes': self.episodes
        }
        
        if self.use_goal_embedding:
            checkpoint['goal_embedder_state_dict'] = self.goal_embedder.state_dict()
        
        torch.save(checkpoint, path)
        print(f"TD3 agent saved to {path}")
    
    def load(self, path: str):
        checkpoint = torch.load(path, map_location=Config.DEVICE)
        
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.actor_target.load_state_dict(checkpoint['actor_target_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        
        if self.use_goal_embedding and 'goal_embedder_state_dict' in checkpoint:
            self.goal_embedder.load_state_dict(checkpoint['goal_embedder_state_dict'])
        
        self.total_it = checkpoint.get('total_it', 0)
        self.episodes = checkpoint.get('episodes', 0)
        
        print(f"TD3 agent loaded from {path}")
