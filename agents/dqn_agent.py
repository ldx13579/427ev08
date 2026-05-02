import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Optional, Tuple, Dict
from enum import Enum
import os

from config import Config
from models import DQN, DuelingDQN, NoisyDQN
from buffers import ReplayBuffer, PrioritizedReplayBuffer


class ReplayType(Enum):
    STANDARD = "standard"
    PRIORITIZED = "prioritized"


class DQNAgent:
    def __init__(self,
                 state_dim: int = Config.STATE_DIM,
                 action_dim: int = Config.ACTION_DIM,
                 replay_type: ReplayType = ReplayType.STANDARD,
                 use_dueling: bool = True,
                 use_noisy: bool = False,
                 learning_rate: float = Config.LEARNING_RATE,
                 gamma: float = Config.GAMMA,
                 tau: float = Config.TAU,
                 epsilon_start: float = Config.EPSILON_START,
                 epsilon_end: float = Config.EPSILON_END,
                 epsilon_decay: float = Config.EPSILON_DECAY,
                 buffer_size: int = Config.BUFFER_SIZE,
                 batch_size: int = Config.BATCH_SIZE,
                 device: torch.device = Config.DEVICE):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.replay_type = replay_type
        self.use_dueling = use_dueling
        self.use_noisy = use_noisy
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = tau
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.device = device
        
        if use_noisy:
            self.q_network = NoisyDQN(state_dim, action_dim).to(device)
            self.target_network = NoisyDQN(state_dim, action_dim).to(device)
        elif use_dueling:
            self.q_network = DuelingDQN(state_dim, action_dim).to(device)
            self.target_network = DuelingDQN(state_dim, action_dim).to(device)
        else:
            self.q_network = DQN(state_dim, action_dim).to(device)
            self.target_network = DQN(state_dim, action_dim).to(device)
        
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        if replay_type == ReplayType.PRIORITIZED:
            self.replay_buffer = PrioritizedReplayBuffer(buffer_size)
        else:
            self.replay_buffer = ReplayBuffer(buffer_size)
        
        self.training_step = 0
        self.update_step = 0
    
    def select_action(self, state: np.ndarray, eval_mode: bool = False) -> int:
        if not eval_mode and not self.use_noisy:
            if np.random.random() < self.epsilon:
                return np.random.randint(0, self.action_dim)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        
        return q_values.argmax().item()
    
    def step(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool) -> Optional[Dict]:
        self.replay_buffer.push(state, action, reward, next_state, done)
        
        self.training_step += 1
        
        info = None
        if self.replay_buffer.is_ready(self.batch_size):
            if self.training_step % Config.UPDATE_EVERY == 0:
                info = self._learn()
            
            if self.training_step % Config.TARGET_UPDATE_EVERY == 0:
                self._soft_update_target()
        
        return info
    
    def _learn(self) -> Dict:
        self.update_step += 1
        
        experiences = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones, weights, indices = experiences
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        weights = torch.FloatTensor(weights).unsqueeze(1).to(self.device)
        
        current_q_values = self.q_network(states).gather(1, actions)
        
        with torch.no_grad():
            next_actions = self.q_network(next_states).argmax(1, keepdim=True)
            next_q_values = self.target_network(next_states).gather(1, next_actions)
            
            target_q_values = rewards + (self.gamma * next_q_values * (1 - dones))
        
        td_errors = target_q_values - current_q_values
        
        if self.replay_type == ReplayType.PRIORITIZED:
            loss = (weights * (td_errors ** 2)).mean()
            priorities = td_errors.abs().squeeze().cpu().detach().numpy()
            self.replay_buffer.update_priorities(indices, priorities)
        else:
            loss = (td_errors ** 2).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        if self.use_noisy:
            self.q_network.reset_noise()
            self.target_network.reset_noise()
        
        self._decay_epsilon()
        
        info = {
            'loss': loss.item(),
            'mean_q': current_q_values.mean().item(),
            'mean_target': target_q_values.mean().item(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'update_step': self.update_step
        }
        
        return info
    
    def _soft_update_target(self):
        for target_param, local_param in zip(self.target_network.parameters(),
                                             self.q_network.parameters()):
            target_param.data.copy_(self.tau * local_param.data + 
                                    (1.0 - self.tau) * target_param.data)
    
    def _hard_update_target(self):
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def _decay_epsilon(self):
        if not self.use_noisy:
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def save(self, path: str, episode: int = 0):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'update_step': self.update_step,
            'episode': episode
        }
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load(self, path: str) -> int:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found at {path}")
        
        checkpoint = torch.load(path, map_location=self.device)
        
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.training_step = checkpoint['training_step']
        self.update_step = checkpoint['update_step']
        
        episode = checkpoint.get('episode', 0)
        print(f"Checkpoint loaded from {path} (episode {episode})")
        
        return episode
    
    def set_eval_mode(self):
        self.q_network.eval()
    
    def set_train_mode(self):
        self.q_network.train()
