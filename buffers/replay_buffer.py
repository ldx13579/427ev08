import numpy as np
from typing import Tuple, Optional
from collections import namedtuple
import random
from config import Config

Experience = namedtuple('Experience', 
                       ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    def __init__(self, capacity: int = Config.BUFFER_SIZE):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool):
        experience = Experience(state, action, reward, next_state, done)
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience
        
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int = Config.BATCH_SIZE) -> Tuple[np.ndarray, ...]:
        experiences = random.sample(self.buffer, batch_size)
        
        states = np.array([e.state for e in experiences], dtype=np.float32)
        actions = np.array([e.action for e in experiences], dtype=np.int64)
        rewards = np.array([e.reward for e in experiences], dtype=np.float32)
        next_states = np.array([e.next_state for e in experiences], dtype=np.float32)
        dones = np.array([e.done for e in experiences], dtype=np.float32)
        
        weights = np.ones(batch_size, dtype=np.float32)
        indices = np.zeros(batch_size, dtype=np.int64)
        
        return states, actions, rewards, next_states, dones, weights, indices
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        pass
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def is_ready(self, batch_size: int = Config.BATCH_SIZE) -> bool:
        return len(self.buffer) >= batch_size


class SumTree:
    def __init__(self, capacity: int):
        self.capacity = 1
        while self.capacity < capacity:
            self.capacity *= 2
        
        self.data = [None] * self.capacity
        self.tree = np.zeros(2 * self.capacity - 1, dtype=np.float32)
        self.data_pointer = 0
        self.size = 0
    
    def _propagate(self, idx: int, change: float):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        
        if parent != 0:
            self._propagate(parent, change)
    
    def _retrieve(self, idx: int, s: float) -> int:
        left = 2 * idx + 1
        right = left + 1
        
        if left >= len(self.tree):
            return idx
        
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])
    
    def total(self) -> float:
        return self.tree[0]
    
    def add(self, priority: float, data: Experience):
        idx = self.data_pointer + self.capacity - 1
        
        self.data[self.data_pointer] = data
        self.update(idx, priority)
        
        self.data_pointer = (self.data_pointer + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def update(self, idx: int, priority: float):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)
    
    def get(self, s: float) -> Tuple[int, float, Experience]:
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        
        return (idx, self.tree[idx], self.data[data_idx])
    
    def __len__(self) -> int:
        return self.size


class PrioritizedReplayBuffer:
    def __init__(self, capacity: int = Config.BUFFER_SIZE,
                 alpha: float = Config.PER_ALPHA,
                 beta_start: float = Config.PER_BETA_START,
                 beta_frames: int = Config.PER_BETA_FRAMES,
                 epsilon: float = Config.PER_EPSILON):
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.epsilon = epsilon
        self.frame = 1
        
        self.sum_tree = SumTree(capacity)
        self.max_priority = 1.0
    
    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool):
        experience = Experience(state, action, reward, next_state, done)
        
        priority = self.max_priority ** self.alpha
        self.sum_tree.add(priority, experience)
    
    def _compute_beta(self) -> float:
        beta = min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)
        self.frame += 1
        return beta
    
    def sample(self, batch_size: int = Config.BATCH_SIZE) -> Tuple[np.ndarray, ...]:
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        indices = []
        priorities = []
        
        total = self.sum_tree.total()
        segment = total / batch_size
        
        for i in range(batch_size):
            s = random.uniform(i * segment, (i + 1) * segment)
            idx, priority, data = self.sum_tree.get(s)
            
            if data is None:
                data = Experience(
                    np.zeros(Config.STATE_DIM, dtype=np.float32),
                    0, 0.0, 
                    np.zeros(Config.STATE_DIM, dtype=np.float32),
                    False
                )
            
            states.append(data.state)
            actions.append(data.action)
            rewards.append(data.reward)
            next_states.append(data.next_state)
            dones.append(data.done)
            indices.append(idx)
            priorities.append(priority)
        
        beta = self._compute_beta()
        priorities = np.array(priorities, dtype=np.float32)
        sampling_probs = priorities / self.sum_tree.total()
        
        weights = (len(self.sum_tree) * sampling_probs) ** (-beta)
        weights = weights / weights.max()
        
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int64)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.float32)
        weights = np.array(weights, dtype=np.float32)
        indices = np.array(indices, dtype=np.int64)
        
        return states, actions, rewards, next_states, dones, weights, indices
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        priorities = np.abs(priorities) + self.epsilon
        
        for idx, priority in zip(indices, priorities):
            priority = priority ** self.alpha
            self.sum_tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)
    
    def __len__(self) -> int:
        return len(self.sum_tree)
    
    def is_ready(self, batch_size: int = Config.BATCH_SIZE) -> bool:
        return len(self.sum_tree) >= batch_size
