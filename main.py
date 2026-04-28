import argparse
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from agents import ReplayType
from utils import Trainer, Comparator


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


def main():
    parser = argparse.ArgumentParser(
        description='DQN for Autonomous Driving Decision Control'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['train', 'compare'],
        default='compare',
        help='Operation mode: train single model or compare ER vs PER'
    )
    
    parser.add_argument(
        '--scenario',
        type=str,
        choices=['lane_keep', 'overtake', 'obstacle_avoid'],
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
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print(f"DQN Autonomous Driving Decision Control")
    print(f"{'='*60}")
    print(f"Mode: {args.mode}")
    print(f"Scenario: {args.scenario}")
    print(f"Training Episodes: {args.episodes}")
    print(f"Device: {Config.DEVICE}")
    print(f"{'='*60}\n")
    
    if args.mode == 'train':
        print(f"\nTraining with {args.replay_type.upper()} experience replay...")
        results = train_single(args.scenario, args.replay_type, args.episodes)
        print("\nTraining completed!")
        print(f"Final average reward: {sum(results['training_logs']['episode_rewards'][-50:])/50:.2f}")
    
    elif args.mode == 'compare':
        results, report = compare_scenarios(args.scenario, args.episodes)
        print("\n\nComparison completed!")
        print(f"Standard ER final reward: {results['convergence']['final_performance']['standard']['mean']:.2f}")
        print(f"Prioritized ER final reward: {results['convergence']['final_performance']['prioritized']['mean']:.2f}")
        print(f"PER Speedup: {results['convergence']['convergence_episode']['standard']/max(1, results['convergence']['convergence_episode']['prioritized']):.2f}x")


if __name__ == '__main__':
    main()
