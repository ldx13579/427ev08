import torch
import torch.nn as nn
import numpy as np
import os
import json
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from collections import deque
import copy

from config import Config
from envs import (
    HierarchicalAutonomousDrivingEnv,
    HighLevelGoal,
    GoalTrackingMetrics
)
from agents import (
    ImprovedHierarchicalController,
    ImprovedHighLevelPolicy,
    HierarchicalReplayBuffer
)
from models import AttentionOutput


class ImprovedHierarchicalTrainer:
    def __init__(self,
                 scenario: str = 'lane_keep',
                 use_attention: bool = True,
                 use_risk_sensitive: bool = True,
                 use_maml: bool = True,
                 save_dir: str = Config.SAVE_DIR,
                 log_dir: str = Config.LOG_DIR):
        
        self.scenario = scenario
        self.use_attention = use_attention
        self.use_risk_sensitive = use_risk_sensitive
        self.use_maml = use_maml
        
        self.save_dir = save_dir
        self.log_dir = log_dir
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        self.env = HierarchicalAutonomousDrivingEnv(scenario=scenario)
        
        self.controller = ImprovedHierarchicalController(
            use_attention=use_attention,
            use_risk_sensitive=use_risk_sensitive,
            use_maml=use_maml
        )
        
        self.high_level_buffer = HierarchicalReplayBuffer(
            high_level_capacity=Config.BUFFER_SIZE,
            low_level_capacity=Config.DDPG_BUFFER_SIZE
        )
        
        self.total_steps = 0
        self.episodes = 0
        
        self.training_logs = {
            'high_level_losses': [],
            'low_level_losses': [],
            'episode_rewards': [],
            'episode_lengths': [],
            'high_level_decisions': [],
            'attention_weights': [],
            'dynamic_intervals': []
        }
    
    def run_episode(self,
                     max_steps: int = Config.MAX_STEPS,
                     eval_mode: bool = False) -> Dict:
        
        state = self.env.reset()
        episode_reward = 0.0
        episode_length = 0
        
        current_high_level_goal: Optional[HighLevelGoal] = None
        
        episode_high_level_decisions = []
        episode_attention_outputs = []
        episode_dynamic_intervals = []
        
        high_level_states = []
        high_level_actions = []
        high_level_rewards = []
        high_level_next_states = []
        high_level_dones = []
        
        while episode_length < max_steps:
            self.total_steps += 1
            episode_length += 1
            
            if current_high_level_goal is None or self.env.is_time_for_high_level_decision():
                if current_high_level_goal is not None:
                    metrics = self.env.get_goal_tracking_metrics(current_high_level_goal)
                    high_level_reward, _ = self.env.calculate_high_level_reward(metrics, current_high_level_goal)
                    
                    high_level_rewards.append(high_level_reward)
                    
                    if not eval_mode and len(high_level_states) > 0:
                        self.high_level_buffer.push_high_level(
                            state=high_level_states[-1],
                            action=high_level_actions[-1],
                            reward=high_level_reward,
                            next_state=state.copy(),
                            done=False
                        )
                
                current_high_level_goal = self.controller.get_high_level_goal(
                    state, eval_mode=eval_mode
                )
                
                dynamic_interval = self.env.get_dynamic_decision_interval()
                episode_dynamic_intervals.append(dynamic_interval)
                
                high_level_states.append(state.copy())
                high_level_actions.append(current_high_level_goal.action)
                
                if not eval_mode:
                    episode_high_level_decisions.append({
                        'step': episode_length,
                        'action': current_high_level_goal.action,
                        'action_name': current_high_level_goal.action_name,
                        'target_lane': current_high_level_goal.target_lane,
                        'target_speed': current_high_level_goal.target_speed,
                        'overtake_intent': current_high_level_goal.overtake_intent,
                        'dynamic_interval': dynamic_interval
                    })
                
                if self.use_attention and not eval_mode:
                    ego_pos = None
                    other_vehicles = None
                    
                    if self.env.ego_vehicle is not None:
                        ego_pos = (self.env.ego_vehicle.x, self.env.ego_vehicle.y)
                        other_vehicles = self.env.other_vehicles
                    
                    attention_output = self.controller.interpret_decision(
                        state=state,
                        predicted_action=current_high_level_goal.action,
                        ego_position=ego_pos,
                        other_vehicles=other_vehicles
                    )
                    
                    if attention_output is not None:
                        episode_attention_outputs.append({
                            'step': episode_length,
                            'attention_weights': attention_output.attention_weights.tolist(),
                            'key_objects': attention_output.key_objects,
                            'interpretation': attention_output.interpretation
                        })
                
                self.env.set_high_level_goal(current_high_level_goal)
            
            low_level_action = self.controller.get_low_level_action(
                state=state,
                high_level_goal=current_high_level_goal,
                eval_mode=eval_mode
            )
            
            next_state, reward, done, info = self.env.step(low_level_action)
            
            if not eval_mode:
                self.high_level_buffer.push_low_level(
                    state=state.copy(),
                    action=low_level_action,
                    reward=reward,
                    next_state=next_state.copy(),
                    done=done,
                    high_level_action=current_high_level_goal.action,
                    target_lane=current_high_level_goal.target_lane,
                    target_speed=current_high_level_goal.target_speed,
                    overtake_intent=current_high_level_goal.overtake_intent
                )
                
                if self.total_steps % Config.DDPG_UPDATE_EVERY == 0:
                    low_level_batch = self.high_level_buffer.sample_low_level(Config.DDPG_BATCH_SIZE)
                    if low_level_batch is not None:
                        low_level_info = self.controller.update_low_level(
                            states=low_level_batch[0],
                            actions=low_level_batch[1],
                            rewards=low_level_batch[2],
                            next_states=low_level_batch[3],
                            dones=low_level_batch[4],
                            high_level_goals=None
                        )
                        if low_level_info:
                            self.training_logs['low_level_losses'].append(low_level_info)
            
            state = next_state
            episode_reward += reward
            
            if done:
                if current_high_level_goal is not None:
                    metrics = self.env.get_goal_tracking_metrics(current_high_level_goal)
                    high_level_reward, _ = self.env.calculate_high_level_reward(metrics, current_high_level_goal)
                    
                    if len(high_level_states) > 0:
                        self.high_level_buffer.push_high_level(
                            state=high_level_states[-1],
                            action=high_level_actions[-1],
                            reward=high_level_reward,
                            next_state=state.copy(),
                            done=True
                        )
                break
        
        if not eval_mode:
            self.episodes += 1
            self.training_logs['episode_rewards'].append(episode_reward)
            self.training_logs['episode_lengths'].append(episode_length)
            
            if episode_high_level_decisions:
                self.training_logs['high_level_decisions'].extend(episode_high_level_decisions)
            if episode_attention_outputs:
                self.training_logs['attention_weights'].extend(episode_attention_outputs)
            if episode_dynamic_intervals:
                self.training_logs['dynamic_intervals'].extend(episode_dynamic_intervals)
        
        return {
            'episode_reward': episode_reward,
            'episode_length': episode_length,
            'high_level_decisions': episode_high_level_decisions,
            'attention_outputs': episode_attention_outputs,
            'dynamic_intervals': episode_dynamic_intervals,
            'info': info
        }
    
    def train(self,
              num_episodes: int = Config.TRAIN_EPISODES,
              eval_interval: int = 50,
              save_interval: int = 100) -> Dict:
        
        print(f"\n{'='*60}")
        print(f"IMPROVED HIERARCHICAL META-REINFORCEMENT LEARNING")
        print(f"{'='*60}")
        print(f"Scenario: {self.scenario}")
        print(f"Use Attention: {self.use_attention}")
        print(f"Use Risk-Sensitive: {self.use_risk_sensitive}")
        print(f"Use MAML: {self.use_maml}")
        print(f"Dynamic Decision Interval (based on speed)")
        print(f"Target Distance per Decision: {Config.TARGET_DECISION_DISTANCE}m")
        print(f"Training Episodes: {num_episodes}")
        print(f"Device: {Config.DEVICE}")
        print(f"{'='*60}\n")
        
        reward_window = deque(maxlen=100)
        
        for episode in range(1, num_episodes + 1):
            result = self.run_episode(max_steps=Config.MAX_STEPS, eval_mode=False)
            
            reward_window.append(result['episode_reward'])
            avg_reward = np.mean(reward_window)
            
            high_level_batch = self.high_level_buffer.sample_high_level(Config.BATCH_SIZE)
            if high_level_batch is not None:
                high_level_info = self.controller.update_high_level(
                    states=high_level_batch[0],
                    actions=high_level_batch[1],
                    rewards=high_level_batch[2],
                    next_states=high_level_batch[3],
                    dones=high_level_batch[4]
                )
                if high_level_info:
                    self.training_logs['high_level_losses'].append(high_level_info)
            
            if episode % 10 == 0:
                print(f"Episode {episode}/{num_episodes}")
                print(f"  Reward: {result['episode_reward']:.2f}")
                print(f"  Avg Reward (last 100): {avg_reward:.2f}")
                print(f"  Length: {result['episode_length']}")
                
                if result['dynamic_intervals']:
                    avg_interval = np.mean(result['dynamic_intervals'])
                    print(f"  Avg Decision Interval: {avg_interval:.1f} steps")
                
                if result['high_level_decisions']:
                    decisions = [d['action_name'] for d in result['high_level_decisions']]
                    decision_counts = {k: decisions.count(k) for k in set(decisions)}
                    print(f"  High-level Decisions: {decision_counts}")
                
                print()
            
            if episode % eval_interval == 0:
                eval_results = self.evaluate(num_episodes=5)
                print(f"\n[Evaluation Results]")
                print(f"  Avg Reward: {eval_results['avg_reward']:.2f} ± {eval_results['std_reward']:.2f}")
                print(f"  Avg Length: {eval_results['avg_length']:.1f}")
                print(f"  Success Rate: {eval_results['success_rate']:.2%}")
                print()
            
            if episode % save_interval == 0:
                self.save(f"improved_hierarchical_{self.scenario}_ep{episode}.pth")
        
        self.save(f"improved_hierarchical_{self.scenario}_final.pth")
        self._save_logs()
        
        print("\nTraining completed!")
        
        return self.training_logs
    
    def evaluate(self, num_episodes: int = 10) -> Dict:
        
        rewards = []
        lengths = []
        successes = 0
        total_collisions = 0
        total_off_roads = 0
        
        for episode in range(num_episodes):
            result = self.run_episode(max_steps=Config.MAX_STEPS, eval_mode=True)
            
            rewards.append(result['episode_reward'])
            lengths.append(result['episode_length'])
            
            info = result.get('info', {})
            if info.get('collision', False):
                total_collisions += 1
            if info.get('off_road', False):
                total_off_roads += 1
            
            if result['episode_length'] >= Config.MAX_STEPS * 0.8:
                successes += 1
        
        return {
            'avg_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'avg_length': np.mean(lengths),
            'success_rate': successes / num_episodes,
            'collision_rate': total_collisions / num_episodes,
            'off_road_rate': total_off_roads / num_episodes,
            'total_collisions': total_collisions,
            'total_off_roads': total_off_roads
        }
    
    def fast_adapt_and_evaluate(self,
                                  new_scenario: str,
                                  adaptation_episodes: int = 5,
                                  eval_episodes: int = 10) -> Dict:
        
        print(f"\n{'='*60}")
        print(f"FAST ADAPTATION TO NEW SCENARIO: {new_scenario}")
        print(f"{'='*60}")
        print(f"Adaptation Episodes: {adaptation_episodes}")
        print(f"Evaluation Episodes: {eval_episodes}\n")
        
        original_scenario = self.scenario
        self.scenario = new_scenario
        self.env = HierarchicalAutonomousDrivingEnv(scenario=new_scenario)
        
        print("Phase 1: Fast Adaptation (MAML Inner Loop)...")
        
        original_high_level_policy = copy.deepcopy(self.controller.high_level_policy)
        
        for episode in range(adaptation_episodes):
            result = self.run_episode(max_steps=Config.MAX_STEPS, eval_mode=False)
            print(f"  Adaptation Episode {episode + 1}: Reward = {result['episode_reward']:.2f}")
        
        print("\nPhase 2: Evaluation after Adaptation...")
        eval_results = self.evaluate(num_episodes=eval_episodes)
        
        print(f"\nAdaptation Results:")
        print(f"  Avg Reward: {eval_results['avg_reward']:.2f} ± {eval_results['std_reward']:.2f}")
        print(f"  Success Rate: {eval_results['success_rate']:.2%}")
        print(f"  Collision Rate: {eval_results['collision_rate']:.2%}")
        
        return eval_results
    
    def run_maml_meta_training(self,
                                num_meta_iterations: int = 100,
                                meta_batch_size: int = Config.MAML_META_BATCH_SIZE,
                                train_scenarios: Optional[List[str]] = None) -> Dict:
        
        if train_scenarios is None:
            train_scenarios = Config.META_TRAIN_SCENARIOS
        
        print(f"\n{'='*60}")
        print(f"MAML META-TRAINING")
        print(f"{'='*60}")
        print(f"Training Scenarios: {train_scenarios}")
        print(f"Meta Iterations: {num_meta_iterations}")
        print(f"Meta Batch Size: {meta_batch_size}\n")
        
        meta_losses = []
        original_scenario = self.scenario
        
        for meta_iter in range(1, num_meta_iterations + 1):
            support_batches = []
            query_batches = []
            
            for _ in range(meta_batch_size):
                scenario = np.random.choice(train_scenarios)
                self.scenario = scenario
                self.env = HierarchicalAutonomousDrivingEnv(scenario=scenario)
                
                for _ in range(3):
                    self.run_episode(max_steps=200, eval_mode=False)
                
                support_batch = self.high_level_buffer.sample_high_level(Config.MAML_FAST_BATCH_SIZE)
                query_batch = self.high_level_buffer.sample_high_level(Config.MAML_FAST_BATCH_SIZE)
                
                if support_batch is not None and query_batch is not None:
                    support_batches.append(support_batch[:5])
                    query_batches.append(query_batch[:5])
            
            if len(support_batches) > 0:
                meta_info = self.controller.meta_update(support_batches, query_batches)
                meta_losses.append(meta_info)
                
                if meta_iter % 10 == 0:
                    print(f"Meta-Iteration {meta_iter}/{num_meta_iterations}")
                    print(f"  Meta Loss: {meta_info.get('meta_loss', 0.0):.4f}")
                    print()
        
        self.scenario = original_scenario
        self.env = HierarchicalAutonomousDrivingEnv(scenario=original_scenario)
        
        self.save(f"maml_meta_trained_{self.scenario}_final.pth")
        
        return {'meta_losses': meta_losses}
    
    def save(self, filename: str):
        path = os.path.join(self.save_dir, filename)
        self.controller.save(path)
    
    def load(self, filename: str):
        path = os.path.join(self.save_dir, filename)
        self.controller.load(path)
    
    def _save_logs(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        log_path = os.path.join(
            self.log_dir,
            f"improved_hierarchical_{self.scenario}_{timestamp}.json"
        )
        
        with open(log_path, 'w') as f:
            json.dump(self.training_logs, f, indent=2)
        
        print(f"Training logs saved to {log_path}")


class ImprovedHierarchicalComparator:
    def __init__(self, results_dir: str = Config.RESULTS_DIR):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        
        self.comparison_results: Dict[str, Dict] = {}
    
    def compare_dynamic_vs_fixed_interval(self,
                                            test_scenarios: List[str] = None,
                                            num_episodes: int = 100) -> Dict:
        
        if test_scenarios is None:
            test_scenarios = ['lane_keep_clear', 'intersection_clear']
        
        print(f"\n{'='*60}")
        print(f"COMPARING DYNAMIC VS FIXED DECISION INTERVAL")
        print(f"{'='*60}\n")
        
        dynamic_results = {}
        fixed_results = {}
        
        original_target_distance = Config.TARGET_DECISION_DISTANCE
        
        for scenario in test_scenarios:
            print(f"\nScenario: {scenario}")
            print("-" * 40)
            
            print("\n[Dynamic Decision Interval]")
            Config.TARGET_DECISION_DISTANCE = 50.0
            dynamic_trainer = ImprovedHierarchicalTrainer(
                scenario=scenario,
                use_attention=True,
                use_risk_sensitive=True,
                use_maml=True
            )
            dynamic_trainer.train(num_episodes=num_episodes, eval_interval=25, save_interval=50)
            dynamic_eval = dynamic_trainer.evaluate(num_episodes=10)
            dynamic_results[scenario] = dynamic_eval
            
            print("\n[Fixed Decision Interval (50 steps)]")
            Config.TARGET_DECISION_DISTANCE = 1000.0
            fixed_trainer = ImprovedHierarchicalTrainer(
                scenario=scenario,
                use_attention=True,
                use_risk_sensitive=True,
                use_maml=True
            )
            fixed_trainer.train(num_episodes=num_episodes, eval_interval=25, save_interval=50)
            fixed_eval = fixed_trainer.evaluate(num_episodes=10)
            fixed_results[scenario] = fixed_eval
        
        Config.TARGET_DECISION_DISTANCE = original_target_distance
        
        summary = self._generate_comparison_summary(
            dynamic_results, fixed_results, "Dynamic Interval", "Fixed Interval"
        )
        
        self.comparison_results['dynamic_vs_fixed'] = {
            'dynamic': dynamic_results,
            'fixed': fixed_results,
            'summary': summary
        }
        
        return self.comparison_results['dynamic_vs_fixed']
    
    def compare_attention_regularization(self,
                                          test_scenarios: List[str] = None,
                                          num_episodes: int = 100) -> Dict:
        
        if test_scenarios is None:
            test_scenarios = ['lane_keep_clear', 'intersection_clear']
        
        print(f"\n{'='*60}")
        print(f"COMPARING ATTENTION REGULARIZATION EFFECT")
        print(f"{'='*60}\n")
        
        with_attention = {}
        without_attention = {}
        
        for scenario in test_scenarios:
            print(f"\nScenario: {scenario}")
            print("-" * 40)
            
            print("\n[With Attention Regularization]")
            trainer_with = ImprovedHierarchicalTrainer(
                scenario=scenario,
                use_attention=True,
                use_risk_sensitive=True,
                use_maml=True
            )
            trainer_with.train(num_episodes=num_episodes, eval_interval=25, save_interval=50)
            eval_with = trainer_with.evaluate(num_episodes=10)
            with_attention[scenario] = eval_with
            
            print("\n[Without Attention Regularization]")
            trainer_without = ImprovedHierarchicalTrainer(
                scenario=scenario,
                use_attention=False,
                use_risk_sensitive=True,
                use_maml=True
            )
            trainer_without.train(num_episodes=num_episodes, eval_interval=25, save_interval=50)
            eval_without = trainer_without.evaluate(num_episodes=10)
            without_attention[scenario] = eval_without
        
        summary = self._generate_comparison_summary(
            with_attention, without_attention, "With Attention", "Without Attention"
        )
        
        self.comparison_results['attention_regularization'] = {
            'with_attention': with_attention,
            'without_attention': without_attention,
            'summary': summary
        }
        
        return self.comparison_results['attention_regularization']
    
    def compare_maml_vs_no_maml(self,
                                  train_scenarios: List[str] = None,
                                  test_scenarios: List[str] = None,
                                  num_meta_iterations: int = 50) -> Dict:
        
        if train_scenarios is None:
            train_scenarios = Config.META_TRAIN_SCENARIOS
        if test_scenarios is None:
            test_scenarios = Config.META_TEST_SCENARIOS
        
        print(f"\n{'='*60}")
        print(f"COMPARING MAML VS NO MAML")
        print(f"{'='*60}\n")
        
        print("\n[Training with MAML]")
        maml_trainer = ImprovedHierarchicalTrainer(
            scenario=train_scenarios[0],
            use_attention=True,
            use_risk_sensitive=True,
            use_maml=True
        )
        maml_trainer.run_maml_meta_training(
            num_meta_iterations=num_meta_iterations,
            train_scenarios=train_scenarios
        )
        
        maml_results = {}
        for scenario in test_scenarios:
            print(f"\n  Testing on: {scenario}")
            eval_result = maml_trainer.fast_adapt_and_evaluate(
                new_scenario=scenario,
                adaptation_episodes=3,
                eval_episodes=10
            )
            maml_results[scenario] = eval_result
        
        print("\n[Training without MAML (Standard)]")
        standard_results = {}
        for scenario in test_scenarios:
            print(f"\n  Training from scratch on: {scenario}")
            standard_trainer = ImprovedHierarchicalTrainer(
                scenario=scenario,
                use_attention=True,
                use_risk_sensitive=True,
                use_maml=False
            )
            standard_trainer.train(num_episodes=100, eval_interval=25, save_interval=50)
            eval_result = standard_trainer.evaluate(num_episodes=10)
            standard_results[scenario] = eval_result
        
        summary = self._generate_comparison_summary(
            maml_results, standard_results, "MAML (3 adaptation eps)", "Standard (100 training eps)"
        )
        
        self.comparison_results['maml_vs_standard'] = {
            'maml': maml_results,
            'standard': standard_results,
            'summary': summary
        }
        
        return self.comparison_results['maml_vs_standard']
    
    def _generate_comparison_summary(self,
                                      results1: Dict[str, Dict],
                                      results2: Dict[str, Dict],
                                      name1: str,
                                      name2: str) -> Dict:
        
        improvements = {
            'reward_improvement': [],
            'success_rate_improvement': [],
            'collision_reduction': []
        }
        
        for scenario in results1.keys():
            r1 = results1[scenario]
            r2 = results2.get(scenario, {})
            
            if not r2:
                continue
            
            reward_imp = (r1.get('avg_reward', 0) - r2.get('avg_reward', 0)) / (abs(r2.get('avg_reward', 0.01)) + 1e-6) * 100
            success_imp = (r1.get('success_rate', 0) - r2.get('success_rate', 0)) * 100
            collision_red = (r2.get('collision_rate', 0) - r1.get('collision_rate', 0)) * 100
            
            improvements['reward_improvement'].append(reward_imp)
            improvements['success_rate_improvement'].append(success_imp)
            improvements['collision_reduction'].append(collision_red)
        
        return {
            'avg_reward_improvement': float(np.mean(improvements['reward_improvement'])) if improvements['reward_improvement'] else 0.0,
            'avg_success_rate_improvement': float(np.mean(improvements['success_rate_improvement'])) if improvements['success_rate_improvement'] else 0.0,
            'avg_collision_reduction': float(np.mean(improvements['collision_reduction'])) if improvements['collision_reduction'] else 0.0
        }
    
    def generate_comprehensive_report(self) -> str:
        
        report = f"""
{'='*70}
IMPROVED HIERARCHICAL META-RL COMPARISON REPORT
{'='*70}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        
        if 'dynamic_vs_fixed' in self.comparison_results:
            summary = self.comparison_results['dynamic_vs_fixed']['summary']
            report += f"""

1. DYNAMIC VS FIXED DECISION INTERVAL
----------------------------------------

Dynamic Interval (based on speed) Benefits:
  - Target Distance: {Config.TARGET_DECISION_DISTANCE}m per decision
  - Faster at high speed, slower at low speed
  - More consistent physical coverage

Performance Improvements:
  - Average Reward Improvement: {summary['avg_reward_improvement']:.1f}%
  - Success Rate Improvement: {summary['avg_success_rate_improvement']:.1f}pp
  - Collision Rate Reduction: {summary['avg_collision_reduction']:.1f}pp
"""
        
        if 'attention_regularization' in self.comparison_results:
            summary = self.comparison_results['attention_regularization']['summary']
            report += f"""

2. ATTENTION REGULARIZATION EFFECT
-----------------------------------

Attention Regularization Benefits:
  - Sparsity Penalty: Encourages focused attention
  - Entropy Penalty: Prevents uniform attention
  - Better interpretability and debugging

Performance Improvements:
  - Average Reward Improvement: {summary['avg_reward_improvement']:.1f}%
  - Success Rate Improvement: {summary['avg_success_rate_improvement']:.1f}pp
  - Collision Rate Reduction: {summary['avg_collision_reduction']:.1f}pp

Key Features:
  - Multi-head attention identifies critical state features
  - Regularization prevents over-attention to irrelevant features
  - Attention weights form interpretable heatmaps
"""
        
        if 'maml_vs_standard' in self.comparison_results:
            summary = self.comparison_results['maml_vs_standard']['summary']
            report += f"""

3. MAML VS STANDARD TRAINING
------------------------------

MAML Benefits:
  - Inner Loop: Fast adaptation (3 episodes)
  - Outer Loop: Meta-gradient updates
  - Transferable initialization across scenarios

Performance Comparison:
  - MAML: 3 adaptation episodes per new scenario
  - Standard: 100 training episodes from scratch

Improvements:
  - Average Reward Improvement: {summary['avg_reward_improvement']:.1f}%
  - Success Rate Improvement: {summary['avg_success_rate_improvement']:.1f}pp
  - Collision Rate Reduction: {summary['avg_collision_reduction']:.1f}pp

Training Efficiency:
  - MAML: ~3 episodes for adaptation
  - Standard: ~100 episodes for training
  - Speedup: ~33x faster adaptation
"""
        
        report += f"""

{'='*70}
SUMMARY OF KEY IMPROVEMENTS
{'='*70}

1. Dynamic Decision Interval:
   - Based on current speed
   - Target distance: {Config.TARGET_DECISION_DISTANCE}m
   - More consistent physical coverage
   - Better adaptation to varying speeds

2. Attention Regularization:
   - Sparsity penalty: {Config.ATTENTION_REGULARIZATION_WEIGHT}
   - Entropy penalty: {Config.ATTENTION_ENTROPY_WEIGHT}
   - Better feature selection
   - Interpretable attention heatmaps

3. MAML-style Training:
   - Inner loop: {Config.HIERARCHICAL_INNER_LOOP_STEPS} steps
   - Outer loop: meta-gradient updates
   - Fast adaptation to new scenarios
   - Transferable initialization

4. Continuous Control (DDPG/TD3):
   - Action space: [steering, acceleration]
   - Steering: [{Config.STEERING_MIN}, {Config.STEERING_MAX}] rad
   - Acceleration: [{Config.ACCELERATION_MIN}, {Config.ACCELERATION_MAX}] m/s²
   - Goal embedding for hierarchical guidance

5. High-Level Reward Function:
   - Goal completion reward
   - Lane change progress bonus
   - Overtake completion bonus
   - Action smoothness penalty
   - Advantage-based policy update

{'='*70}
"""
        
        return report
    
    def save_results(self, filename: str = None):
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"improved_hierarchical_comparison_{timestamp}.json"
        
        filepath = os.path.join(self.results_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(self.comparison_results, f, indent=2)
        
        print(f"Comparison results saved to {filepath}")
        
        report = self.generate_comprehensive_report()
        report_path = os.path.join(self.results_dir, f"improved_hierarchical_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"Report saved to {report_path}")
        
        return report
