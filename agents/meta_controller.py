import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, List, Optional, Callable
from dataclasses import dataclass
from enum import Enum
import copy

from config import Config
from models import RiskAwareDQN


class TaskType(Enum):
    LANE_KEEPING = "lane_keeping"
    OVERTAKING = "overtaking"
    OBSTACLE_AVOID = "obstacle_avoid"
    INTERSECTION = "intersection"
    CONSTRUCTION = "construction"


@dataclass
class Task:
    task_type: TaskType
    weather: str
    road_condition: str
    scenario_name: str
    friction_coeff: float
    visibility_factor: float
    
    def get_context(self) -> np.ndarray:
        weather_map = {"clear": 0.0, "rainy": 0.5, "snowy": 1.0}
        road_map = {"normal": 0.0, "construction": 1.0}
        
        context = np.array([
            weather_map[self.weather],
            road_map[self.road_condition],
            self.friction_coeff,
            self.visibility_factor,
            1.0 if self.task_type == TaskType.INTERSECTION else 0.0,
            1.0 if self.task_type == TaskType.CONSTRUCTION else 0.0,
        ], dtype=np.float32)
        
        return context


class MAMLCopyMixin:
    @staticmethod
    def update_params(model: nn.Module,
                       loss: torch.Tensor,
                       lr: float,
                       first_order: bool = False) -> nn.Module:
        updated_model = copy.deepcopy(model)
        
        params = list(updated_model.named_parameters())
        grads = torch.autograd.grad(
            loss,
            [p for _, p in params],
            create_graph=not first_order,
            allow_unused=True
        )
        
        for (name, param), grad in zip(params, grads):
            if grad is not None:
                param.data = param.data - lr * grad
        
        return updated_model


class MetaController(nn.Module, MAMLCopyMixin):
    def __init__(self,
                 state_dim: int = Config.STATE_DIM,
                 action_dim: int = Config.ACTION_DIM,
                 hidden_dim: int = 128,
                 meta_lr: float = Config.MAML_META_LR,
                 adaptation_lr: float = Config.MAML_ADAPTATION_LR,
                 adaptation_steps: int = Config.MAML_ADAPTATION_STEPS,
                 use_risk_sensitive: bool = True):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.meta_lr = meta_lr
        self.adaptation_lr = adaptation_lr
        self.adaptation_steps = adaptation_steps
        self.use_risk_sensitive = use_risk_sensitive
        
        self.base_network = RiskAwareDQN(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            use_dueling=True
        )
        
        self.meta_optimizer = optim.Adam(self.base_network.parameters(), lr=meta_lr)
        
        self.target_network = copy.deepcopy(self.base_network)
        self.target_network.eval()
        
        self.gamma = Config.GAMMA
        self.tau = Config.TAU
        
        self._task_specific_params: Dict[str, nn.Module] = {}
    
    def forward(self, state: torch.Tensor, task_params: Optional[nn.Module] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        network = task_params if task_params is not None else self.base_network
        return network(state)
    
    def get_q_values(self, 
                     state: torch.Tensor, 
                     task_params: Optional[nn.Module] = None) -> torch.Tensor:
        network = task_params if task_params is not None else self.base_network
        q_values, risk_probs = network(state)
        
        if self.use_risk_sensitive:
            q_values = q_values - Config.RISK_SENSITIVE_COEFFICIENT * risk_probs * Config.COLLISION_RISK_WEIGHT
        
        return q_values
    
    def compute_loss(self,
                     model: nn.Module,
                     states: torch.Tensor,
                     actions: torch.Tensor,
                     rewards: torch.Tensor,
                     next_states: torch.Tensor,
                     dones: torch.Tensor,
                     collision_risks: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        q_values, risk_probs = model(states)
        current_q = q_values.gather(1, actions)
        
        with torch.no_grad():
            next_q_values, next_risk = self.target_network(next_states)
            next_actions = next_q_values.argmax(1, keepdim=True)
            next_q = next_q_values.gather(1, next_actions)
            
            if self.use_risk_sensitive:
                next_q = next_q - Config.RISK_SENSITIVE_COEFFICIENT * next_risk.gather(1, next_actions) * Config.COLLISION_RISK_WEIGHT
            
            target_q = rewards + (self.gamma * next_q * (1 - dones))
        
        td_error = target_q - current_q
        q_loss = F.mse_loss(current_q, target_q)
        
        total_loss = q_loss
        
        if self.use_risk_sensitive and collision_risks is not None:
            collision_risks = collision_risks.unsqueeze(1)
            predicted_risk = risk_probs.gather(1, actions)
            risk_loss = F.binary_cross_entropy(predicted_risk, torch.clamp(collision_risks, 0.0, 1.0))
            total_loss = q_loss + 0.5 * risk_loss
        
        return total_loss, q_loss
    
    def adapt_to_task(self,
                      task_batch: Tuple,
                      num_steps: Optional[int] = None) -> nn.Module:
        if num_steps is None:
            num_steps = self.adaptation_steps
        
        adapted_params = copy.deepcopy(self.base_network)
        adapted_params.train()
        
        states, actions, rewards, next_states, dones, collision_risks = task_batch
        
        states = torch.FloatTensor(states).to(Config.DEVICE)
        actions = torch.LongTensor(actions).unsqueeze(1).to(Config.DEVICE)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(Config.DEVICE)
        next_states = torch.FloatTensor(next_states).to(Config.DEVICE)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(Config.DEVICE)
        collision_risks = torch.FloatTensor(collision_risks).to(Config.DEVICE)
        
        for _ in range(num_steps):
            loss, _ = self.compute_loss(
                adapted_params,
                states, actions, rewards, next_states, dones, collision_risks
            )
            
            adapted_params = self.update_params(
                adapted_params,
                loss,
                self.adaptation_lr,
                first_order=True
            )
        
        return adapted_params
    
    def meta_update(self,
                    support_batches: List[Tuple],
                    query_batches: List[Tuple]) -> Dict[str, float]:
        self.meta_optimizer.zero_grad()
        
        total_meta_loss = 0.0
        total_q_loss = 0.0
        
        for support_batch, query_batch in zip(support_batches, query_batches):
            adapted_params = self.adapt_to_task(support_batch, num_steps=1)
            
            q_states, q_actions, q_rewards, q_next_states, q_dones, q_risks = query_batch
            
            q_states = torch.FloatTensor(q_states).to(Config.DEVICE)
            q_actions = torch.LongTensor(q_actions).unsqueeze(1).to(Config.DEVICE)
            q_rewards = torch.FloatTensor(q_rewards).unsqueeze(1).to(Config.DEVICE)
            q_next_states = torch.FloatTensor(q_next_states).to(Config.DEVICE)
            q_dones = torch.FloatTensor(q_dones).unsqueeze(1).to(Config.DEVICE)
            q_risks = torch.FloatTensor(q_risks).to(Config.DEVICE)
            
            meta_loss, q_loss = self.compute_loss(
                adapted_params,
                q_states, q_actions, q_rewards, q_next_states, q_dones, q_risks
            )
            
            total_meta_loss = total_meta_loss + meta_loss
            total_q_loss = total_q_loss + q_loss
        
        avg_meta_loss = total_meta_loss / len(support_batches)
        avg_q_loss = total_q_loss / len(support_batches)
        
        avg_meta_loss.backward()
        self.meta_optimizer.step()
        
        self._soft_update_target()
        
        return {
            'meta_loss': avg_meta_loss.item(),
            'q_loss': avg_q_loss.item()
        }
    
    def _soft_update_target(self):
        for target_param, param in zip(self.target_network.parameters(),
                                       self.base_network.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )
    
    def save_task_params(self, task_id: str, params: nn.Module):
        self._task_specific_params[task_id] = copy.deepcopy(params)
    
    def load_task_params(self, task_id: str) -> Optional[nn.Module]:
        return self._task_specific_params.get(task_id, None)
    
    def get_initialized_params(self) -> nn.Module:
        return copy.deepcopy(self.base_network)
    
    def save(self, path: str):
        checkpoint = {
            'base_network_state_dict': self.base_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'meta_optimizer_state_dict': self.meta_optimizer.state_dict(),
            'task_specific_params': {
                k: v.state_dict() for k, v in self._task_specific_params.items()
            }
        }
        torch.save(checkpoint, path)
        print(f"Meta-controller saved to {path}")
    
    def load(self, path: str):
        checkpoint = torch.load(path, map_location=Config.DEVICE)
        
        self.base_network.load_state_dict(checkpoint['base_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.meta_optimizer.load_state_dict(checkpoint['meta_optimizer_state_dict'])
        
        task_params = checkpoint.get('task_specific_params', {})
        self._task_specific_params = {}
        
        print(f"Meta-controller loaded from {path}")


class FastAdapter:
    def __init__(self,
                 meta_controller: MetaController,
                 adaptation_lr: float = Config.MAML_ADAPTATION_LR,
                 adaptation_steps: int = Config.MAML_ADAPTATION_STEPS):
        self.meta_controller = meta_controller
        self.adaptation_lr = adaptation_lr
        self.adaptation_steps = adaptation_steps
        
        self._adapted_params: Optional[nn.Module] = None
        self._adaptation_buffer: List = []
    
    def collect_experience(self,
                            state: np.ndarray,
                            action: int,
                            reward: float,
                            next_state: np.ndarray,
                            done: bool,
                            collision_risk: float = 0.0):
        experience = (state, action, reward, next_state, done, collision_risk)
        self._adaptation_buffer.append(experience)
    
    def fast_adapt(self, num_steps: Optional[int] = None) -> nn.Module:
        if len(self._adaptation_buffer) < Config.MAML_FAST_BATCH_SIZE:
            return self.meta_controller.get_initialized_params()
        
        if num_steps is None:
            num_steps = self.adaptation_steps
        
        indices = np.random.choice(
            len(self._adaptation_buffer),
            min(Config.MAML_FAST_BATCH_SIZE, len(self._adaptation_buffer)),
            replace=False
        )
        
        batch = self._batch_experiences(
            [self._adaptation_buffer[i] for i in indices]
        )
        
        self._adapted_params = self.meta_controller.adapt_to_task(batch, num_steps)
        
        return self._adapted_params
    
    def _batch_experiences(self, experiences: List) -> Tuple:
        states = np.array([e[0] for e in experiences], dtype=np.float32)
        actions = np.array([e[1] for e in experiences], dtype=np.int64)
        rewards = np.array([e[2] for e in experiences], dtype=np.float32)
        next_states = np.array([e[3] for e in experiences], dtype=np.float32)
        dones = np.array([e[4] for e in experiences], dtype=np.float32)
        collision_risks = np.array([e[5] for e in experiences], dtype=np.float32)
        
        return (states, actions, rewards, next_states, dones, collision_risks)
    
    def select_action(self, state: np.ndarray, eval_mode: bool = False) -> Tuple[int, float]:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(Config.DEVICE)
        
        with torch.no_grad():
            if self._adapted_params is not None:
                q_values, risk_probs = self._adapted_params(state_tensor)
            else:
                q_values, risk_probs = self.meta_controller.base_network(state_tensor)
            
            if self.meta_controller.use_risk_sensitive:
                risk_adjusted_q = q_values - Config.RISK_SENSITIVE_COEFFICIENT * risk_probs * Config.COLLISION_RISK_WEIGHT
                
                if eval_mode:
                    safe_mask = risk_probs < Config.RISK_THRESHOLD
                    if safe_mask.any():
                        safe_q = risk_adjusted_q.clone()
                        safe_q[~safe_mask] = -float('inf')
                        action = safe_q.argmax().item()
                    else:
                        action = risk_adjusted_q.argmax().item()
                else:
                    action = risk_adjusted_q.argmax().item()
            else:
                action = q_values.argmax().item()
        
        collision_risk = risk_probs[0, action].item()
        
        return action, collision_risk
    
    def reset(self):
        self._adapted_params = None
        self._adaptation_buffer = []


class TaskSampler:
    def __init__(self):
        self.meta_train_tasks = Config.META_TRAIN_SCENARIOS
        self.meta_test_tasks = Config.META_TEST_SCENARIOS
    
    def sample_task(self, is_train: bool = True) -> Task:
        if is_train:
            scenario_name = np.random.choice(self.meta_train_tasks)
        else:
            scenario_name = np.random.choice(self.meta_test_tasks)
        
        return self._create_task_from_name(scenario_name)
    
    def _create_task_from_name(self, scenario_name: str) -> Task:
        parts = scenario_name.split('_')
        
        if len(parts) >= 3:
            base_task = parts[0] + '_' + parts[1]
            weather = parts[2]
        else:
            base_task = scenario_name
            weather = 'clear'
        
        task_type_map = {
            'lane_keep': TaskType.LANE_KEEPING,
            'overtake': TaskType.OVERTAKING,
            'obstacle_avoid': TaskType.OBSTACLE_AVOID,
            'intersection': TaskType.INTERSECTION,
            'construction': TaskType.CONSTRUCTION
        }
        
        task_type = task_type_map.get(base_task, TaskType.LANE_KEEPING)
        
        road_condition = 'construction' if 'construction' in scenario_name else 'normal'
        
        from config import WeatherCondition
        weather_map = {
            'clear': WeatherCondition.CLEAR,
            'rainy': WeatherCondition.RAINY,
            'snowy': WeatherCondition.SNOWY
        }
        
        weather_enum = weather_map.get(weather, WeatherCondition.CLEAR)
        
        from config import Config
        friction_coeff = Config.FRICTION_COEFFICIENT[weather_enum]
        visibility_factor = Config.VISIBILITY_FACTOR[weather_enum]
        
        return Task(
            task_type=task_type,
            weather=weather,
            road_condition=road_condition,
            scenario_name=scenario_name,
            friction_coeff=friction_coeff,
            visibility_factor=visibility_factor
        )
    
    def sample_batch(self, batch_size: int, is_train: bool = True) -> List[Task]:
        return [self.sample_task(is_train) for _ in range(batch_size)]
