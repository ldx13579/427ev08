import torch
import torch.nn as nn
import numpy as np
import os
import json
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from collections import deque

from config import Config
from envs import AutonomousDrivingEnv
from agents import MetaController, FastAdapter, TaskSampler, Task
from models import RiskBuffer


class MetaTrainer:
    def __init__(self,
                 use_risk_sensitive: bool = True,
                 save_dir: str = Config.SAVE_DIR,
                 log_dir: str = Config.LOG_DIR):
        
        self.use_risk_sensitive = use_risk_sensitive
        self.save_dir = save_dir
        self.log_dir = log_dir
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        self.meta_controller = MetaController(
            use_risk_sensitive=use_risk_sensitive
        )
        
        self.task_sampler = TaskSampler()
        
        self.meta_logs = {
            'meta_losses': [],
            'q_losses': [],
            'task_rewards': {},
            'task_success_rates': {}
        }
        
        self.replay_buffers: Dict[str, RiskBuffer] = {}
    
    def _get_or_create_buffer(self, task_name: str) -> RiskBuffer:
        if task_name not in self.replay_buffers:
            self.replay_buffers[task_name] = RiskBuffer(Config.BUFFER_SIZE)
        return self.replay_buffers[task_name]
    
    def _collect_task_data(self,
                           task: Task,
                           num_episodes: int = 5,
                           use_adapted: bool = False) -> Tuple[RiskBuffer, List[float]]:
        env = AutonomousDrivingEnv(scenario=task.scenario_name)
        buffer = RiskBuffer(Config.BUFFER_SIZE)
        
        adapter = FastAdapter(self.meta_controller)
        
        episode_rewards = []
        
        for episode in range(num_episodes):
            state = env.reset()
            episode_reward = 0.0
            
            for step in range(Config.MAX_STEPS):
                if use_adapted and len(adapter._adaptation_buffer) >= Config.MAML_FAST_BATCH_SIZE:
                    adapter.fast_adapt(num_steps=1)
                
                action, collision_risk = adapter.select_action(state)
                next_state, reward, done, info = env.step(action)
                
                buffer.push(state, action, reward, next_state, done, collision_risk)
                adapter.collect_experience(state, action, reward, next_state, done, collision_risk)
                
                state = next_state
                episode_reward += reward
                
                if done:
                    break
            
            episode_rewards.append(episode_reward)
        
        return buffer, episode_rewards
    
    def _sample_from_buffer(self, buffer: RiskBuffer, batch_size: int) -> Tuple:
        if not buffer.is_ready(batch_size):
            return None
        
        return buffer.sample(batch_size)
    
    def train(self,
              num_meta_iterations: int = 100,
              meta_batch_size: int = Config.MAML_META_BATCH_SIZE,
              episodes_per_task: int = 5) -> Dict:
        
        print(f"Starting meta-training for {num_meta_iterations} iterations...")
        print(f"Using risk-sensitive value function: {self.use_risk_sensitive}")
        print("-" * 60)
        
        for meta_iter in range(1, num_meta_iterations + 1):
            tasks = self.task_sampler.sample_batch(meta_batch_size, is_train=True)
            
            support_batches = []
            query_batches = []
            task_rewards = []
            
            for task in tasks:
                buffer, rewards = self._collect_task_data(task, episodes_per_task)
                
                support_batch = self._sample_from_buffer(buffer, Config.MAML_FAST_BATCH_SIZE)
                query_batch = self._sample_from_buffer(buffer, Config.MAML_FAST_BATCH_SIZE)
                
                if support_batch is not None and query_batch is not None:
                    support_batches.append(support_batch[:6])
                    query_batches.append(query_batch[:6])
                    task_rewards.append(np.mean(rewards))
            
            if len(support_batches) > 0:
                meta_info = self.meta_controller.meta_update(support_batches, query_batches)
                
                self.meta_logs['meta_losses'].append(meta_info['meta_loss'])
                self.meta_logs['q_losses'].append(meta_info['q_loss'])
                
                for task, reward in zip(tasks, task_rewards):
                    task_name = task.scenario_name
                    if task_name not in self.meta_logs['task_rewards']:
                        self.meta_logs['task_rewards'][task_name] = []
                    self.meta_logs['task_rewards'][task_name].append(reward)
            
            if meta_iter % 10 == 0:
                print(f"Meta-Iteration {meta_iter}/{num_meta_iterations}")
                print(f"  Meta Loss: {meta_info['meta_loss']:.4f}")
                print(f"  Q Loss: {meta_info['q_loss']:.4f}")
                print(f"  Avg Task Reward: {np.mean(task_rewards):.2f}")
                print()
            
            if meta_iter % 50 == 0:
                checkpoint_name = f"meta_controller_iter{meta_iter}.pth"
                checkpoint_path = os.path.join(self.save_dir, checkpoint_name)
                self.meta_controller.save(checkpoint_path)
        
        final_checkpoint = os.path.join(self.save_dir, "meta_controller_final.pth")
        self.meta_controller.save(final_checkpoint)
        
        self._save_logs()
        
        print("Meta-training completed!")
        
        return self.meta_logs
    
    def fast_adapt_and_evaluate(self,
                                  scenario_name: str,
                                  num_adaptation_episodes: int = 3,
                                  num_eval_episodes: int = 10) -> Dict:
        
        print(f"\nFast adaptation and evaluation on: {scenario_name}")
        print(f"Adaptation episodes: {num_adaptation_episodes}")
        print("-" * 50)
        
        env = AutonomousDrivingEnv(scenario=scenario_name)
        adapter = FastAdapter(self.meta_controller)
        
        print("Phase 1: Fast adaptation...")
        adaptation_rewards = []
        
        for episode in range(num_adaptation_episodes):
            state = env.reset()
            episode_reward = 0.0
            
            for step in range(Config.MAX_STEPS):
                action, collision_risk = adapter.select_action(state)
                next_state, reward, done, info = env.step(action)
                
                adapter.collect_experience(state, action, reward, next_state, done, collision_risk)
                
                state = next_state
                episode_reward += reward
                
                if done:
                    break
            
            adaptation_rewards.append(episode_reward)
            
            if len(adapter._adaptation_buffer) >= Config.MAML_FAST_BATCH_SIZE:
                adapter.fast_adapt()
                print(f"  Adaptation episode {episode + 1}: Reward = {episode_reward:.2f}")
        
        print("\nPhase 2: Evaluation after adaptation...")
        
        eval_rewards = []
        eval_lengths = []
        total_collisions = 0
        total_off_roads = 0
        lane_keeping_scores = []
        speeds = []
        collision_risks = []
        
        adapter._adapted_params = adapter.fast_adapt(num_steps=Config.MAML_ADAPTATION_STEPS)
        
        for episode in range(num_eval_episodes):
            state = env.reset()
            episode_reward = 0.0
            episode_lane_scores = []
            episode_speeds = []
            episode_risks = []
            
            for step in range(Config.MAX_STEPS):
                action, collision_risk = adapter.select_action(state, eval_mode=True)
                next_state, reward, done, info = env.step(action)
                
                state = next_state
                episode_reward += reward
                
                if info.get('collision', False):
                    total_collisions += 1
                if info.get('off_road', False):
                    total_off_roads += 1
                if 'lane_keeping' in info:
                    episode_lane_scores.append(info['lane_keeping'])
                if 'speed' in info:
                    episode_speeds.append(info['speed'])
                
                episode_risks.append(collision_risk)
                
                if done:
                    break
            
            eval_rewards.append(episode_reward)
            eval_lengths.append(step + 1)
            
            if episode_lane_scores:
                lane_keeping_scores.append(np.mean(episode_lane_scores))
            if episode_speeds:
                speeds.append(np.mean(episode_speeds))
            if episode_risks:
                collision_risks.append(np.mean(episode_risks))
        
        results = {
            'adaptation_rewards': adaptation_rewards,
            'eval_rewards': eval_rewards,
            'eval_lengths': eval_lengths,
            'avg_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'avg_length': np.mean(eval_lengths),
            'collision_rate': total_collisions / num_eval_episodes,
            'off_road_rate': total_off_roads / num_eval_episodes,
            'total_collisions': total_collisions,
            'total_off_roads': total_off_roads,
            'avg_lane_keeping': np.mean(lane_keeping_scores) if lane_keeping_scores else 0.0,
            'avg_speed': np.mean(speeds) if speeds else 0.0,
            'avg_collision_risk': np.mean(collision_risks) if collision_risks else 0.0,
            'success_rate': self._calculate_success_rate(eval_lengths, total_collisions, total_off_roads)
        }
        
        print(f"  Avg Reward: {results['avg_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"  Avg Steps: {results['avg_length']:.1f}")
        print(f"  Collision Rate: {results['collision_rate']:.2%}")
        print(f"  Off-Road Rate: {results['off_road_rate']:.2%}")
        print(f"  Avg Lane Keeping: {results['avg_lane_keeping']:.4f}")
        print(f"  Avg Speed: {results['avg_speed']:.2f} m/s")
        print(f"  Avg Collision Risk: {results['avg_collision_risk']:.4f}")
        print(f"  Success Rate: {results['success_rate']:.2%}")
        
        return results
    
    def _calculate_success_rate(self,
                                lengths: List[int],
                                collisions: int,
                                off_roads: int) -> float:
        total = len(lengths)
        successful = 0
        
        for length in lengths:
            if length >= Config.MAX_STEPS * 0.8:
                successful += 1
        
        return successful / total
    
    def _save_logs(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        log_path = os.path.join(
            self.log_dir,
            f"meta_training_{'risk_sensitive' if self.use_risk_sensitive else 'standard'}_{timestamp}.json"
        )
        
        serializable_logs = {}
        for key, value in self.meta_logs.items():
            if isinstance(value, dict):
                serializable_logs[key] = {k: v for k, v in value.items()}
            else:
                serializable_logs[key] = value
        
        with open(log_path, 'w') as f:
            json.dump(serializable_logs, f, indent=2)
        
        print(f"Meta-training logs saved to {log_path}")
