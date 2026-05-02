import argparse
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from agents import ReplayType
from utils import (
    Trainer, 
    Comparator, 
    MetaTrainer, 
    MetaComparator,
    HierarchicalTrainer,
    HierarchicalComparator,
    ImprovedHierarchicalTrainer,
    ImprovedHierarchicalComparator
)


def train_single(scenario: str, replay_type: str, 
                 num_episodes: int = Config.TRAIN_EPISODES):
    
    replay_enum = ReplayType.PRIORITIZED if replay_type == 'prioritized' else ReplayType.STANDARD
    
    trainer = Trainer(
        scenario=scenario,
        replay_type=replay_enum,
        use_dueling=True,
        use_noisy=False
    )
    
    results = trainer.train(
        num_episodes=num_episodes,
        eval_interval=50,
        save_interval=100
    )
    
    return results


def compare_scenarios(scenario: str, num_episodes: int = Config.TRAIN_EPISODES):
    
    print(f"\n{'='*60}")
    print(f"Starting comparison for scenario: {scenario}")
    print(f"{'='*60}\n")
    
    print("\n--- Training with Standard Experience Replay ---")
    er_results = train_single(scenario, 'standard', num_episodes)
    
    print("\n--- Training with Prioritized Experience Replay ---")
    per_results = train_single(scenario, 'prioritized', num_episodes)
    
    print("\n--- Starting Evaluation ---")
    
    comparator = Comparator(scenario=scenario)
    
    from agents import DQNAgent, ReplayType
    
    er_agent = DQNAgent(replay_type=ReplayType.STANDARD)
    per_agent = DQNAgent(replay_type=ReplayType.PRIORITIZED)
    
    er_checkpoint = os.path.join(
        Config.SAVE_DIR,
        f"dqn_{scenario}_standard_final.pth"
    )
    per_checkpoint = os.path.join(
        Config.SAVE_DIR,
        f"dqn_{scenario}_prioritized_final.pth"
    )
    
    if os.path.exists(er_checkpoint):
        er_agent.load(er_checkpoint)
    
    if os.path.exists(per_checkpoint):
        per_agent.load(per_checkpoint)
    
    print("\nEvaluating Standard ER agent...")
    er_eval = comparator.evaluate_agent(er_agent, num_episodes=Config.EVAL_EPISODES)
    
    print("\nEvaluating Prioritized ER agent...")
    per_eval = comparator.evaluate_agent(per_agent, num_episodes=Config.EVAL_EPISODES)
    
    print("\n--- Analyzing Convergence ---")
    convergence_results = comparator.compare_convergence(
        er_results['training_logs'],
        per_results['training_logs']
    )
    
    print("\n--- Generating Comparison Report ---")
    report = comparator.generate_comparison_report(
        er_eval, per_eval, convergence_results
    )
    
    print(report)
    
    report_path = os.path.join(Config.RESULTS_DIR, f"comparison_report_{scenario}.txt")
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"\nReport saved to: {report_path}")
    
    all_results = {
        'er_training': er_results['training_logs'],
        'per_training': per_results['training_logs'],
        'er_evaluation': er_eval,
        'per_evaluation': per_eval,
        'convergence': convergence_results
    }
    
    comparator.save_comparison_results(all_results)
    
    return all_results, report


def run_meta_training(num_iterations: int = 100, use_risk_sensitive: bool = True):
    
    print(f"\n{'='*60}")
    print(f"META-TRAINING with {'Risk-Sensitive' if use_risk_sensitive else 'Standard'} Value Function")
    print(f"{'='*60}\n")
    print(f"Meta-Training Iterations: {num_iterations}")
    print(f"Device: {Config.DEVICE}")
    print("-" * 60)
    
    meta_trainer = MetaTrainer(use_risk_sensitive=use_risk_sensitive)
    
    results = meta_trainer.train(
        num_meta_iterations=num_iterations,
        meta_batch_size=Config.MAML_META_BATCH_SIZE
    )
    
    print("\nMeta-Training completed!")
    
    return results, meta_trainer


def run_fast_adaptation(meta_trainer = None,
                         scenario: str = 'lane_keep_snowy',
                         adaptation_episodes: int = 3,
                         eval_episodes: int = 10):
    
    if meta_trainer is None:
        meta_trainer = MetaTrainer(use_risk_sensitive=True)
    
    print(f"\n{'='*60}")
    print(f"FAST ADAPTATION Evaluation")
    print(f"{'='*60}\n")
    print(f"Test Scenario: {scenario}")
    print(f"Adaptation Episodes: {adaptation_episodes}")
    print(f"Evaluation Episodes: {eval_episodes}")
    print("-" * 60)
    
    results = meta_trainer.fast_adapt_and_evaluate(
        scenario_name=scenario,
        num_adaptation_episodes=adaptation_episodes,
        num_eval_episodes=eval_episodes
    )
    
    return results


def run_comprehensive_comparison(comparison_type: str = 'all',
                                   test_scenarios: list = None):
    
    print(f"\n{'='*60}")
    print(f"COMPREHENSIVE COMPARISON: {comparison_type.upper()}")
    print(f"{'='*60}\n")
    
    comparator = MetaComparator()
    
    if comparison_type == 'all' or comparison_type == 'standard_vs_meta':
        print("\n--- Comparison 1: Standard DQN vs Meta-DQN ---\n")
        comparator.compare_standard_vs_meta(
            test_scenarios=test_scenarios,
            num_episodes=15
        )
    
    if comparison_type == 'all' or comparison_type == 'risk_vs_no_risk':
        print("\n--- Comparison 2: Risk-Sensitive vs Standard ---\n")
        comparator.compare_risk_sensitive(
            test_scenarios=test_scenarios,
            num_episodes=15
        )
    
    if comparison_type == 'all' or comparison_type == 'adaptation_speed':
        print("\n--- Comparison 3: Adaptation Speed Analysis ---\n")
        comparator.compare_adaptation_speed(
            scenario='lane_keep_snowy',
            adaptation_steps_list=[0, 1, 3, 5, 10]
        )
    
    if comparison_type == 'all' or comparison_type == 'intersection':
        print("\n--- Comparison 4: Intersection Performance ---\n")
        comparator.compare_intersection_performance(num_episodes=20)
    
    print("\n--- Generating Comprehensive Report ---\n")
    report = comparator.save_results()
    print(report)
    
    return comparator.comparison_results, report


def train_hierarchical(scenario: str = 'lane_keep',
                        use_attention: bool = True,
                        use_risk_sensitive: bool = True,
                        num_episodes: int = Config.TRAIN_EPISODES):
    
    print(f"\n{'='*60}")
    print(f"HIERARCHICAL META-REINFORCEMENT LEARNING TRAINING")
    print(f"{'='*60}\n")
    print(f"Scenario: {scenario}")
    print(f"Use Attention Interpreter: {use_attention}")
    print(f"Use Risk-Sensitive Value Function: {use_risk_sensitive}")
    print(f"Training Episodes: {num_episodes}")
    print(f"High-level Decision Interval: {Config.HIGH_LEVEL_DECISION_INTERVAL} steps (~5 seconds)")
    print(f"Device: {Config.DEVICE}")
    print("-" * 60)
    
    trainer = HierarchicalTrainer(
        scenario=scenario,
        use_attention=use_attention,
        use_risk_sensitive=use_risk_sensitive
    )
    
    results = trainer.train(
        num_episodes=num_episodes,
        eval_interval=50,
        save_interval=100
    )
    
    print("\nTraining completed!")
    
    return results, trainer


def run_hierarchical_comparison(comparison_type: str = 'all'):
    
    print(f"\n{'='*60}")
    print(f"HIERARCHICAL RL COMPARISON: {comparison_type.upper()}")
    print(f"{'='*60}\n")
    
    comparator = HierarchicalComparator()
    
    if comparison_type == 'all' or comparison_type == 'hierarchical_vs_standard':
        print("\n--- Comparison 1: Hierarchical Meta-RL vs Standard DQN ---\n")
        comparator.compare_hierarchical_vs_standard(
            num_train_episodes=100,
            num_eval_episodes=10
        )
    
    if comparison_type == 'all' or comparison_type == 'attention_effect':
        print("\n--- Comparison 2: Attention Interpreter Effect ---\n")
        comparator.compare_attention_effect(
            num_train_episodes=100
        )
    
    if comparison_type == 'all' or comparison_type == 'fast_adaptation':
        print("\n--- Comparison 3: Fast Adaptation Performance ---\n")
        comparator.compare_fast_adaptation(
            meta_train_episodes=200,
            adaptation_episodes_list=[0, 1, 3, 5, 10]
        )
    
    print("\n--- Generating Hierarchical Comparison Report ---\n")
    report = comparator.save_results()
    print(report)
    
    return comparator.comparison_results, report


def train_improved_hierarchical(scenario: str = 'lane_keep',
                                  use_attention: bool = True,
                                  use_risk_sensitive: bool = True,
                                  use_maml: bool = True,
                                  num_episodes: int = Config.TRAIN_EPISODES):
    
    print(f"\n{'='*70}")
    print(f"IMPROVED HIERARCHICAL META-REINFORCEMENT LEARNING")
    print(f"{'='*70}\n")
    print(f"Key Features:")
    print(f"  - Dynamic Decision Interval (based on speed)")
    print(f"  - Continuous Control (DDPG/TD3)")
    print(f"  - MAML-style Inner/Outer Loop Training: {use_maml}")
    print(f"  - Attention Regularization: {use_attention}")
    print(f"  - High-Level Advantage-Based Reward: {use_risk_sensitive}")
    print(f"\nConfiguration:")
    print(f"  Scenario: {scenario}")
    print(f"  Training Episodes: {num_episodes}")
    print(f"  Target Distance per Decision: {Config.TARGET_DECISION_DISTANCE}m")
    print(f"  Device: {Config.DEVICE}")
    print("-" * 70)
    
    trainer = ImprovedHierarchicalTrainer(
        scenario=scenario,
        use_attention=use_attention,
        use_risk_sensitive=use_risk_sensitive,
        use_maml=use_maml
    )
    
    results = trainer.train(
        num_episodes=num_episodes,
        eval_interval=50,
        save_interval=100
    )
    
    print("\nImproved Hierarchical Training completed!")
    
    return results, trainer


def run_maml_meta_training(num_meta_iterations: int = 100,
                            train_scenarios: list = None):
    
    print(f"\n{'='*70}")
    print(f"MAML META-TRAINING with DYNAMIC DECISION INTERVAL")
    print(f"{'='*70}\n")
    
    if train_scenarios is None:
        train_scenarios = Config.META_TRAIN_SCENARIOS
    
    print(f"Training Scenarios: {train_scenarios}")
    print(f"Meta-Iterations: {num_meta_iterations}")
    print(f"Inner Loop Steps: {Config.HIERARCHICAL_INNER_LOOP_STEPS}")
    print(f"Meta Batch Size: {Config.MAML_META_BATCH_SIZE}")
    print(f"Device: {Config.DEVICE}")
    print("-" * 70)
    
    trainer = ImprovedHierarchicalTrainer(
        scenario=train_scenarios[0],
        use_attention=True,
        use_risk_sensitive=True,
        use_maml=True
    )
    
    results = trainer.run_maml_meta_training(
        num_meta_iterations=num_meta_iterations,
        meta_batch_size=Config.MAML_META_BATCH_SIZE,
        train_scenarios=train_scenarios
    )
    
    print("\nMAML Meta-Training completed!")
    
    return results, trainer


def run_improved_comparison(comparison_type: str = 'all'):
    
    print(f"\n{'='*70}")
    print(f"IMPROVED HIERARCHICAL RL COMPARISON")
    print(f"{'='*70}\n")
    
    comparator = ImprovedHierarchicalComparator()
    
    if comparison_type == 'all' or comparison_type == 'dynamic_vs_fixed':
        print("\n--- Comparison 1: Dynamic vs Fixed Decision Interval ---\n")
        comparator.compare_dynamic_vs_fixed_interval(
            num_episodes=100
        )
    
    if comparison_type == 'all' or comparison_type == 'attention_reg':
        print("\n--- Comparison 2: Attention Regularization Effect ---\n")
        comparator.compare_attention_regularization(
            num_episodes=100
        )
    
    if comparison_type == 'all' or comparison_type == 'maml_vs_no_maml':
        print("\n--- Comparison 3: MAML vs Standard Training ---\n")
        comparator.compare_maml_vs_no_maml(
            num_meta_iterations=50
        )
    
    print("\n--- Generating Improved Hierarchical Comparison Report ---\n")
    report = comparator.save_results()
    print(report)
    
    return comparator.comparison_results, report


def demonstrate_attention_interpreter(scenario: str = 'intersection_clear',
                                        num_demonstrations: int = 3):
    
    print(f"\n{'='*60}")
    print(f"ATTENTION INTERPRETER DEMONSTRATION")
    print(f"{'='*60}\n")
    print(f"Scenario: {scenario}")
    print(f"Number of demonstrations: {num_demonstrations}")
    print("-" * 60)
    
    trainer = HierarchicalTrainer(
        scenario=scenario,
        use_attention=True,
        use_risk_sensitive=True
    )
    
    print("\nCollecting attention visualizations...\n")
    
    os.makedirs(Config.VISUALIZATION_DIR, exist_ok=True)
    
    for demo in range(num_demonstrations):
        print(f"\n--- Demonstration {demo + 1} ---\n")
        
        result = trainer.train_episode(max_steps=100, eval_mode=True)
        
        if result['attention_outputs']:
            for i, att_output in enumerate(result['attention_outputs'][:3]):
                print(f"\n  Step {att_output['step']}:")
                print(f"  {'-'*50}")
                print(att_output['interpretation'])
                print()
                
                viz_path = os.path.join(
                    Config.VISUALIZATION_DIR,
                    f"attention_demo{demo+1}_step{att_output['step']}.json"
                )
                
                if trainer.env.ego_vehicle is not None:
                    ego_pos = (trainer.env.ego_vehicle.x, trainer.env.ego_vehicle.y)
                    other_vehicles = trainer.env.other_vehicles
                    
                    if trainer.controller.decision_interpreter is not None:
                        from models import AttentionOutput
                        att_obj = AttentionOutput(
                            attention_weights=np.array(att_output['attention_weights']),
                            heatmap=np.array([]),
                            key_objects=att_output['key_objects'],
                            interpretation=att_output['interpretation']
                        )
                        
                        viz_data = trainer.controller.decision_interpreter.generate_visualization_data(
                            attention_output=att_obj,
                            ego_position=ego_pos,
                            other_vehicles=other_vehicles,
                            save_path=viz_path
                        )
                        
                        print(f"  Visualization saved to: {viz_path}")
        
        print(f"\n  Episode Reward: {result['episode_reward']:.2f}")
        print(f"  Episode Length: {result['episode_length']}")
    
    print(f"\n{'='*60}")
    print("Attention Interpreter Demonstration Completed!")
    print(f"Visualizations saved to: {Config.VISUALIZATION_DIR}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description='DQN + Hierarchical Meta-RL for Autonomous Driving Decision Control'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['train', 'compare', 'meta_train', 'fast_adapt', 'comprehensive',
                 'hierarchical_train', 'hierarchical_compare', 'attention_demo',
                 'improved_train', 'maml_meta_train', 'improved_compare'],
        default='train',
        help='''Operation mode:
        - train: Train a single DQN model
        - compare: Compare ER vs PER
        - meta_train: Train meta-controller with MAML
        - fast_adapt: Fast adaptation to new scenario
        - comprehensive: Run all comparisons
        - hierarchical_train: Train hierarchical meta-RL system
        - hierarchical_compare: Compare hierarchical vs standard
        - attention_demo: Demonstrate attention interpreter
        - improved_train: Train with dynamic interval + attention reg + MAML
        - maml_meta_train: Run MAML meta-training with dynamic interval
        - improved_compare: Compare improved features
        '''
    )
    
    parser.add_argument(
        '--scenario',
        type=str,
        choices=['lane_keep', 'overtake', 'obstacle_avoid', 
                 'intersection', 'lane_keep_snowy', 'lane_keep_rainy',
                 'intersection_clear', 'intersection_rainy', 'construction_rainy',
                 'lane_keep_clear'],
        default='lane_keep',
        help='Driving scenario to train/evaluate'
    )
    
    parser.add_argument(
        '--replay_type',
        type=str,
        choices=['standard', 'prioritized'],
        default='standard',
        help='Experience replay type (for train mode only)'
    )
    
    parser.add_argument(
        '--episodes',
        type=int,
        default=Config.TRAIN_EPISODES,
        help='Number of training episodes'
    )
    
    parser.add_argument(
        '--meta_iterations',
        type=int,
        default=100,
        help='Number of meta-training iterations'
    )
    
    parser.add_argument(
        '--adaptation_episodes',
        type=int,
        default=3,
        help='Number of fast adaptation episodes'
    )
    
    parser.add_argument(
        '--use_risk_sensitive',
        action='store_true',
        default=True,
        help='Use risk-sensitive value function'
    )
    
    parser.add_argument(
        '--no_risk_sensitive',
        action='store_false',
        dest='use_risk_sensitive',
        help='Do NOT use risk-sensitive value function'
    )
    
    parser.add_argument(
        '--use_attention',
        action='store_true',
        default=True,
        help='Use attention interpreter with regularization'
    )
    
    parser.add_argument(
        '--no_attention',
        action='store_false',
        dest='use_attention',
        help='Do NOT use attention interpreter'
    )
    
    parser.add_argument(
        '--use_maml',
        action='store_true',
        default=True,
        help='Use MAML-style inner/outer loop training'
    )
    
    parser.add_argument(
        '--no_maml',
        action='store_false',
        dest='use_maml',
        help='Do NOT use MAML training'
    )
    
    parser.add_argument(
        '--comparison_type',
        type=str,
        choices=['all', 'standard_vs_meta', 'risk_vs_no_risk', 
                 'adaptation_speed', 'intersection',
                 'hierarchical_vs_standard', 'attention_effect', 'fast_adaptation',
                 'dynamic_vs_fixed', 'attention_reg', 'maml_vs_no_maml'],
        default='all',
        help='Type of comparison to run'
    )
    
    parser.add_argument(
        '--high_level_interval',
        type=int,
        default=Config.HIGH_LEVEL_DECISION_INTERVAL,
        help='High-level decision interval in steps (for non-dynamic mode)'
    )
    
    parser.add_argument(
        '--target_distance',
        type=float,
        default=Config.TARGET_DECISION_DISTANCE,
        help='Target distance per high-level decision (meters)'
    )
    
    args = parser.parse_args()
    
    Config.TARGET_DECISION_DISTANCE = args.target_distance
    
    print(f"\n{'='*70}")
    print(f"HIERARCHICAL META-REINFORCEMENT LEARNING")
    print(f"for Autonomous Driving Decision Control")
    print(f"{'='*70}")
    print(f"Mode: {args.mode}")
    print(f"Device: {Config.DEVICE}")
    
    if 'improved' in args.mode or 'maml' in args.mode:
        print(f"Dynamic Decision Interval: Enabled")
        print(f"Target Distance per Decision: {Config.TARGET_DECISION_DISTANCE}m")
        print(f"Attention Regularization: {'Enabled' if args.use_attention else 'Disabled'}")
        print(f"MAML Training: {'Enabled' if args.use_maml else 'Disabled'}")
    
    print(f"{'='*70}\n")
    
    if args.mode == 'train':
        print(f"\nTraining with {args.replay_type.upper()} experience replay...")
        print(f"Scenario: {args.scenario}")
        print(f"Episodes: {args.episodes}")
        
        results = train_single(args.scenario, args.replay_type, args.episodes)
        print("\nTraining completed!")
        print(f"Final average reward: {sum(results['training_logs']['episode_rewards'][-50:])/50:.2f}")
    
    elif args.mode == 'compare':
        results, report = compare_scenarios(args.scenario, args.episodes)
        print("\n\nComparison completed!")
        print(f"Standard ER final reward: {results['convergence']['final_performance']['standard']['mean']:.2f}")
        print(f"Prioritized ER final reward: {results['convergence']['final_performance']['prioritized']['mean']:.2f}")
        print(f"PER Speedup: {results['convergence']['convergence_episode']['standard']/max(1, results['convergence']['convergence_episode']['prioritized']):.2f}x")
    
    elif args.mode == 'meta_train':
        print(f"\nMeta-Training with {'Risk-Sensitive' if args.use_risk_sensitive else 'Standard'} value function...")
        print(f"Meta-Iterations: {args.meta_iterations}")
        
        results, meta_trainer = run_meta_training(
            num_iterations=args.meta_iterations,
            use_risk_sensitive=args.use_risk_sensitive
        )
    
    elif args.mode == 'fast_adapt':
        print(f"\nFast Adaptation on scenario: {args.scenario}")
        print(f"Adaptation episodes: {args.adaptation_episodes}")
        print(f"Using risk-sensitive: {args.use_risk_sensitive}")
        
        meta_trainer = MetaTrainer(use_risk_sensitive=args.use_risk_sensitive)
        
        results = run_fast_adaptation(
            meta_trainer=meta_trainer,
            scenario=args.scenario,
            adaptation_episodes=args.adaptation_episodes
        )
        
        print(f"\nFast Adaptation Results:")
        print(f"  Avg Reward: {results['avg_reward']:.2f}")
        print(f"  Success Rate: {results['success_rate']:.2%}")
        print(f"  Collision Rate: {results['collision_rate']:.2%}")
        print(f"  Avg Speed: {results['avg_speed']:.2f} m/s")
    
    elif args.mode == 'comprehensive':
        print(f"\nRunning comprehensive comparison: {args.comparison_type}")
        print(f"Using risk-sensitive: {args.use_risk_sensitive}")
        
        results, report = run_comprehensive_comparison(
            comparison_type=args.comparison_type
        )
        
        print("\nComprehensive comparison completed!")
    
    elif args.mode == 'hierarchical_train':
        print(f"\nHierarchical Meta-RL Training:")
        print(f"  Scenario: {args.scenario}")
        print(f"  Use Attention: {args.use_attention}")
        print(f"  Use Risk-Sensitive: {args.use_risk_sensitive}")
        print(f"  High-level Interval: {args.high_level_interval} steps")
        print(f"  Episodes: {args.episodes}")
        
        results, trainer = train_hierarchical(
            scenario=args.scenario,
            use_attention=args.use_attention,
            use_risk_sensitive=args.use_risk_sensitive,
            num_episodes=args.episodes
        )
    
    elif args.mode == 'hierarchical_compare':
        print(f"\nHierarchical Comparison: {args.comparison_type}")
        
        results, report = run_hierarchical_comparison(
            comparison_type=args.comparison_type
        )
    
    elif args.mode == 'improved_train':
        print(f"\nImproved Hierarchical Meta-RL Training (Dynamic Interval + Attention Reg + MAML):")
        print(f"  Scenario: {args.scenario}")
        print(f"  Use Attention Regularization: {args.use_attention}")
        print(f"  Use Risk-Sensitive: {args.use_risk_sensitive}")
        print(f"  Use MAML Training: {args.use_maml}")
        print(f"  Target Distance per Decision: {Config.TARGET_DECISION_DISTANCE}m")
        print(f"  Episodes: {args.episodes}")
        
        results, trainer = train_improved_hierarchical(
            scenario=args.scenario,
            use_attention=args.use_attention,
            use_risk_sensitive=args.use_risk_sensitive,
            use_maml=args.use_maml,
            num_episodes=args.episodes
        )
    
    elif args.mode == 'maml_meta_train':
        print(f"\nMAML Meta-Training with Dynamic Decision Interval:")
        print(f"  Meta-Iterations: {args.meta_iterations}")
        print(f"  Use Attention Regularization: {args.use_attention}")
        print(f"  Use Risk-Sensitive: {args.use_risk_sensitive}")
        print(f"  Target Distance per Decision: {Config.TARGET_DECISION_DISTANCE}m")
        
        results, trainer = run_maml_meta_training(
            num_meta_iterations=args.meta_iterations
        )
    
    elif args.mode == 'improved_compare':
        print(f"\nImproved Hierarchical Comparison: {args.comparison_type}")
        
        results, report = run_improved_comparison(
            comparison_type=args.comparison_type
        )
    
    elif args.mode == 'attention_demo':
        print(f"\nAttention Interpreter Demonstration:")
        print(f"  Scenario: {args.scenario}")
        
        demonstrate_attention_interpreter(
            scenario=args.scenario,
            num_demonstrations=3
        )


if __name__ == '__main__':
    main()
