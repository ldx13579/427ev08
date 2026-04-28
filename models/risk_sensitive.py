import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass

from config import Config


@dataclass
class RiskMetrics:
    collision_probability: float
    variance_estimate: float
    cvar_estimate: float
    risk_sensitive_value: float


class RiskSensitiveValueFunction(nn.Module):
    def __init__(self,
                 state_dim: int = Config.STATE_DIM,
                 action_dim: int = Config.ACTION_DIM,
                 hidden_dim: int = 128,
                 risk_coefficient: float = Config.RISK_SENSITIVE_COEFFICIENT):
        super().__init__()
        
        self.risk_coefficient = risk_coefficient
        
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        self.q_value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        self.variance_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softplus()
        )
        
        self.collision_risk_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Sigmoid()
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.state_encoder(state)
        
        q_values = self.q_value_head(features)
        variances = self.variance_head(features) + 1e-6
        collision_probs = self.collision_risk_head(features)
        
        return q_values, variances, collision_probs
    
    def get_risk_sensitive_q(self,
                              state: torch.Tensor,
                              action: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, RiskMetrics]:
        q_values, variances, collision_probs = self.forward(state)
        
        if action is not None:
            q_values = q_values.gather(1, action)
            variances = variances.gather(1, action)
            collision_probs = collision_probs.gather(1, action)
        
        standard_deviations = torch.sqrt(variances)
        
        risk_averse_term = -self.risk_coefficient * standard_deviations
        
        collision_penalty = -Config.COLLISION_RISK_WEIGHT * collision_probs
        
        risk_sensitive_q = q_values + risk_averse_term + collision_penalty
        
        mean_collision_prob = collision_probs.mean().item()
        mean_variance = variances.mean().item()
        
        cvar_alpha = 0.95
        cvar_z = torch.tensor(1.645, device=state.device)
        cvar_estimate = (q_values - cvar_z * standard_deviations).mean().item()
        
        risk_metrics = RiskMetrics(
            collision_probability=mean_collision_prob,
            variance_estimate=mean_variance,
            cvar_estimate=cvar_estimate,
            risk_sensitive_value=risk_sensitive_q.mean().item()
        )
        
        return risk_sensitive_q, risk_metrics
    
    def select_risk_sensitive_action(self,
                                      state: torch.Tensor,
                                      eval_mode: bool = False) -> Tuple[int, RiskMetrics]:
        with torch.no_grad():
            risk_sensitive_q, risk_metrics = self.get_risk_sensitive_q(state)
            
            if eval_mode:
                collision_probs = self.forward(state)[2]
                safe_actions_mask = collision_probs < Config.RISK_THRESHOLD
                
                if safe_actions_mask.any():
                    safe_q = risk_sensitive_q.clone()
                    safe_q[~safe_actions_mask] = -float('inf')
                    action = safe_q.argmax(dim=1).item()
                else:
                    action = risk_sensitive_q.argmax(dim=1).item()
            else:
                action = risk_sensitive_q.argmax(dim=1).item()
        
        return action, risk_metrics


class RiskAwareDQN(nn.Module):
    def __init__(self,
                 state_dim: int = Config.STATE_DIM,
                 action_dim: int = Config.ACTION_DIM,
                 hidden_dim: int = 128,
                 use_dueling: bool = True):
        super().__init__()
        
        self.use_dueling = use_dueling
        
        if use_dueling:
            self.feature_net = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU()
            )
            
            self.value_stream = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
            
            self.advantage_stream = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, action_dim)
            )
            
            self.risk_stream = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, action_dim),
                nn.Sigmoid()
            )
        else:
            self.q_net = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, action_dim)
            )
            
            self.risk_net = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, action_dim),
                nn.Sigmoid()
            )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_dueling:
            features = self.feature_net(state)
            value = self.value_stream(features)
            advantage = self.advantage_stream(features)
            risk = self.risk_stream(features)
            
            q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        else:
            q_values = self.q_net(state)
            risk = self.risk_net(state)
        
        return q_values, risk
    
    def get_risk_adjusted_q(self,
                             state: torch.Tensor,
                             risk_coefficient: float = Config.RISK_SENSITIVE_COEFFICIENT) -> torch.Tensor:
        q_values, risk_probs = self.forward(state)
        
        risk_adjusted_q = q_values - risk_coefficient * risk_probs * Config.COLLISION_RISK_WEIGHT
        
        return risk_adjusted_q


class RiskBuffer:
    def __init__(self, capacity: int = Config.BUFFER_SIZE):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self,
             state: np.ndarray,
             action: int,
             reward: float,
             next_state: np.ndarray,
             done: bool,
             collision_risk: float = 0.0):
        experience = (state, action, reward, next_state, done, collision_risk)
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience
        
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int = Config.BATCH_SIZE) -> Tuple:
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        
        states = np.array([self.buffer[i][0] for i in indices], dtype=np.float32)
        actions = np.array([self.buffer[i][1] for i in indices], dtype=np.int64)
        rewards = np.array([self.buffer[i][2] for i in indices], dtype=np.float32)
        next_states = np.array([self.buffer[i][3] for i in indices], dtype=np.float32)
        dones = np.array([self.buffer[i][4] for i in indices], dtype=np.float32)
        collision_risks = np.array([self.buffer[i][5] for i in indices], dtype=np.float32)
        
        weights = np.ones(batch_size, dtype=np.float32)
        sample_indices = np.zeros(batch_size, dtype=np.int64)
        
        return states, actions, rewards, next_states, dones, collision_risks, weights, sample_indices
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def is_ready(self, batch_size: int = Config.BATCH_SIZE) -> bool:
        return len(self.buffer) >= batch_size
