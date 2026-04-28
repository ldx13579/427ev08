import numpy as np
import torch
import os
from typing import Dict, List, Tuple
import json
from datetime import datetime

from config import Config
from envs import AutonomousDrivingEnv
from agents import DQNAgent, ReplayType


class Trainer:
    def __init__(self,
                 scenario: str = 'lane_keep',
                 replay_type: ReplayType = ReplayType.STANDARD,
                 use_dueling: bool = True,
                 use_noisy: bool = False,
                 save_dir: str = Config.SAVE_DIR,
                 log_dir: str = Config.LOG_DIR):
        
        self.scenario = scenario
        self.replay_type = replay_type
        self.use_dueling = use_dueling
        self.use_noisy = use_noisy
        
        self.save_dir = save_dir
        self.log_dir = log_dir
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        self.env = AutonomousDrivingEnv(scenario=scenario)
        self.agent = DQNAgent(
            replay_type=replay_type,
            use_dueling=use_dueling,
            use_noisy=use_noisy
        )
        
        self.training_logs = {
            'episode_rewards': [],
            'episode_lengths': [],
            'losses': [],
            'mean_q_values': [],
            'epsilons': [],
            'collisions': [],
            'off_roads': [],
            'lane_keeping_scores': []
        }
        
        self.eval_logs = {
            'episode_rewards': [],
            'episode_lengths': [],
            'collisions': [],
            'off_roads': [],
            'lane_keeping_scores': [],
            'average_speeds': []
        }
    
    def train(self,
              num_episodes: int = Config.TRAIN_EPISODES,
              max_steps: int = Config.MAX_STEPS,
              eval_interval: int = 50,
              save_interval: int = 100) -> Dict:
        
        print(f"Starting training for {num_episodes} episodes...")
        print(f"Scenario: {self.scenario}")
        print(f"Replay type: {self.replay_type.value}")
        print(f"Using Dueling DQN: {self.use_dueling}")
        print(f"Using Noisy Nets: {self.use_noisy}")
        print("-" * 50)
        
        for episode in range(1, num_episodes + 1):
            state = self.env.reset()
            episode_reward = 0.0
            episode_losses = []
            episode_q_values = []
            collisions = 0
            off_roads = 0
            lane_keeping_scores = []
            
            self.agent.set_train_mode()
            
            for step in range(max_steps):
                action = self.agent.select_action(state)
                next_state, reward, done, info = self.env.step(action)
                
                training_info = self.agent.step(state, action, reward, next_state, done)
                
                if training_info:
                    episode_losses.append(training_info['loss'])
                    episode_q_values.append(training_info['mean_q'])
                
                state = next_state
                episode_reward += reward
                
                if info.get('collision', False):
                    collisions += 1
                if info.get('off_road', False):
                    off_roads += 1
                if 'lane_keeping' in info:
                    lane_keeping_scores.append(info['lane_keeping'])
                
                if done:
                    break
            
            avg_loss = np.mean(episode_losses) if episode_losses else 0.0
            avg_q = np.mean(episode_q_values) if episode_q_values else 0.0
            avg_lane_keeping = np.mean(lane_keeping_scores) if lane_keeping_scores else 0.0
            
            self.training_logs['episode_rewards'].append(episode_reward)
            self.training_logs['episode_lengths'].append(step + 1)
            self.training_logs['losses'].append(avg_loss)
            self.training_logs['mean_q_values'].append(avg_q)
            self.training_logs['epsilons'].append(self.agent.epsilon)
            self.training_logs['collisions'].append(collisions)
            self.training_logs['off_roads'].append(off_roads)
            self.training_logs['lane_keeping_scores'].append(avg_lane_keeping)
            
            if episode % 10 == 0:
                print(f"Episode {episode}/{num_episodes}")
                print(f"  Reward: {episode_reward:.2f}")
                print(f"  Steps: {step + 1}")
                print(f"  Avg Loss: {avg_loss:.4f}")
                print(f"  Avg Q-value: {avg_q:.4f}")
                print(f"  Epsilon: {self.agent.epsilon:.4f}")
                print(f"  Collisions: {collisions}")
                print(f"  Lane Keeping Score: {avg_lane_keeping:.4f}")
                print()
            
            if episode % eval_interval == 0:
                self._evaluate(episode)
            
            if episode % save_interval == 0:
                checkpoint_name = f"dqn_{self.scenario}_{self.replay_type.value}_ep{episode}.pth"
                checkpoint_path = os.path.join(self.save_dir, checkpoint_name)
                self.agent.save(checkpoint_path, episode)
        
        final_checkpoint = f"dqn_{self.scenario}_{self.replay_type.value}_final.pth"
        final_path = os.path.join(self.save_dir, final_checkpoint)
        self.agent.save(final_path, num_episodes)
        
        self._save_logs()
        
        print("Training completed!")
        
        return {
            'training_logs': self.training_logs,
            'eval_logs': self.eval_logs
        }
    
    def _evaluate(self, episode: int, num_eval_episodes: int = 10):
        print(f"\nEvaluating at episode {episode}...")
        
        eval_rewards = []
        eval_lengths = []
        eval_collisions = 0
        eval_off_roads = 0
        eval_lane_keeping = []
        eval_speeds = []
        
        self.agent.set_eval_mode()
        
        for eval_ep in range(num_eval_episodes):
            state = self.env.reset()
            eval_reward = 0.0
            
            for step in range(Config.MAX_STEPS):
                action = self.agent.select_action(state, eval_mode=True)
                next_state, reward, done, info = self.env.step(action)
                
                eval_reward += reward
                state = next_state
                
                if info.get('collision', False):
                    eval_collisions += 1
                if info.get('off_road', False):
                    eval_off_roads += 1
                if 'lane_keeping' in info:
                    eval_lane_keeping.append(info['lane_keeping'])
                if 'speed' in info:
                    eval_speeds.append(info['speed'])
                
                if done:
                    break
            
            eval_rewards.append(eval_reward)
            eval_lengths.append(step + 1)
        
        avg_reward = np.mean(eval_rewards)
        avg_length = np.mean(eval_lengths)
        avg_lane_keeping = np.mean(eval_lane_keeping) if eval_lane_keeping else 0.0
        avg_speed = np.mean(eval_speeds) if eval_speeds else 0.0
        
        self.eval_logs['episode_rewards'].append(avg_reward)
        self.eval_logs['episode_lengths'].append(avg_length)
        self.eval_logs['collisions'].append(eval_collisions)
        self.eval_logs['off_roads'].append(eval_off_roads)
        self.eval_logs['lane_keeping_scores'].append(avg_lane_keeping)
        self.eval_logs['average_speeds'].append(avg_speed)
        
        print(f"  Evaluation Results:")
        print(f"    Avg Reward: {avg_reward:.2f}")
        print(f"    Avg Steps: {avg_length:.1f}")
        print(f"    Total Collisions: {eval_collisions}")
        print(f"    Total Off-roads: {eval_off_roads}")
        print(f"    Avg Lane Keeping: {avg_lane_keeping:.4f}")
        print(f"    Avg Speed: {avg_speed:.2f} m/s")
        print()
    
    def _save_logs(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        training_log_path = os.path.join(
            self.log_dir, 
            f"training_{self.scenario}_{self.replay_type.value}_{timestamp}.json"
        )
        
        eval_log_path = os.path.join(
            self.log_dir,
            f"evaluation_{self.scenario}_{self.replay_type.value}_{timestamp}.json"
        )
        
        with open(training_log_path, 'w') as f:
            json.dump(self.training_logs, f, indent=2)
        
        with open(eval_log_path, 'w') as f:
            json.dump(self.eval_logs, f, indent=2)
        
        print(f"Training logs saved to {training_log_path}")
        print(f"Evaluation logs saved to {eval_log_path}")
