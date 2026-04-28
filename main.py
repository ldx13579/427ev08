import argparse
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from agents import ReplayType
from utils import Trainer, Comparator, MetaTrainer, MetaComparator, ComparisonType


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


def run_fast_adaptation(meta_trainer: MetaTrainer = None,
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


def main():
    parser = argparse.ArgumentParser(
        description='DQN + Meta-Learning for Autonomous Driving Decision Control'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['train', 'compare', 'meta_train', 'fast_adapt', 'comprehensive'],
        default='train',
        help='''Operation mode:
        - train: Train a single DQN model
        - compare: Compare ER vs PER
        - meta_train: Train meta-controller with MAML
        - fast_adapt: Fast adaptation to new scenario
        - comprehensive: Run all comparisons
        '''
    )
    
    parser.add_argument(
        '--scenario',
        type=str,
        choices=['lane_keep', 'overtake', 'obstacle_avoid', 
                 'intersection', 'lane_keep_snowy', 'lane_keep_rainy',
                 'intersection_clear', 'intersection_rainy'],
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
        '--comparison_type',
        type=str,
        choices=['all', 'standard_vs_meta', 'risk_vs_no_risk', 
                 'adaptation_speed', 'intersection'],
        default='all',
        help='Type of comparison to run'
    )
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print(f"DQN + Meta-Learning for Autonomous Driving Decision Control")
    print(f"{'='*60}")
    print(f"Mode: {args.mode}")
    print(f"Device: {Config.DEVICE}")
    print(f"{'='*60}\n")
    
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


if __name__ == '__main__':
    main()
