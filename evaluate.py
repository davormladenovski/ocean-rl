"""
Evaluation script for trained OceanRL models.
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
from stable_baselines3 import SAC, PPO, TD3, DQN
from omegaconf import OmegaConf

from oceanrl.envs.ocean_env import OceanEnv
from oceanrl.render.renderer_pygame import PygameRenderer
from oceanrl.utils.seeding import set_seed
from oceanrl.utils.record import EpisodeRecorder


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    return OmegaConf.load(config_path)


def load_model(model_path: str, algorithm: str, env: OceanEnv) -> Any:
    """
    Load a trained model.
    
    Args:
        model_path: Path to saved model
        algorithm: Algorithm name
        env: Environment instance
        
    Returns:
        Loaded model
    """
    if algorithm.upper() == "SAC":
        return SAC.load(model_path, env=env)
    elif algorithm.upper() == "PPO":
        return PPO.load(model_path, env=env)
    elif algorithm.upper() == "TD3":
        return TD3.load(model_path, env=env)
    elif algorithm.upper() == "DQN":
        return DQN.load(model_path, env=env)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")


def run_episode(
    env: OceanEnv,
    model: Any,
    renderer: PygameRenderer,
    recorder: EpisodeRecorder,
    max_steps: int = 1000,
    render: bool = True
) -> Dict[str, Any]:
    """
    Run a single evaluation episode.
    
    Args:
        env: Environment instance
        model: Trained model
        renderer: Renderer for visualization
        recorder: Episode recorder
        max_steps: Maximum steps per episode
        render: Whether to render the episode
        
    Returns:
        Episode statistics
    """
    obs, _ = env.reset()
    done = False
    step_count = 0
    total_reward = 0.0
    episode_rewards = []
    
    while not done and step_count < max_steps:
        # Get action from model
        action, _ = model.predict(obs, deterministic=True)
        
        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        total_reward += reward
        episode_rewards.append(reward)
        step_count += 1
        
        # Render and record
        if render:
            frame = renderer.render(
                agent_pos=info["agent_pos"],
                agent_vel=info["agent_vel"],
                agent_energy=info["agent_energy"],
                goal_pos=info["goal_pos"],
                current_field=getattr(env, 'current_field', None),
                info=info
            )
            
            recorder.add_frame(frame)
    
    # Extract episode statistics from info
    episode_stats = info.get("episode_stats", {})
    
    return {
        "total_reward": total_reward,
        "episode_length": step_count,
        "goal_reached": info.get("goal_reached", False),
        "final_energy": info.get("agent_energy", 0),
        "final_distance": info.get("distance_to_goal", 0),
        "episode_rewards": episode_rewards,
        "distance_traveled": episode_stats.get("distance_traveled", 0.0),
        "energy_used": episode_stats.get("energy_used", 0.0),
        "collisions_avoided": episode_stats.get("collisions_avoided", 0),
        "food_eaten": episode_stats.get("food_eaten", 0)
    }


def evaluate_model(
    model_path: str,
    env_config: Dict[str, Any],
    n_episodes: int = 5,
    render: bool = True,
    record: bool = True,
    seed: int = 42
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Evaluate a trained model.
    
    Args:
        model_path: Path to saved model
        env_config: Environment configuration
        n_episodes: Number of episodes to evaluate
        render: Whether to render episodes
        record: Whether to record episodes
        seed: Random seed
        
    Returns:
        Tuple of (episode statistics list, summary statistics dict)
    """
    # Set seed
    set_seed(seed)
    
    # Create environment
    env = OceanEnv(env_config)
    
    # Determine algorithm from model path
    model_name = Path(model_path).stem
    algorithm = "SAC"  # Default
    for algo in ["SAC", "PPO", "TD3", "DQN"]:
        if algo.lower() in model_name.lower():
            algorithm = algo
            break
    
    # Load model
    model = load_model(model_path, algorithm, env)
    
    # Create renderer
    renderer = PygameRenderer(
        width=env_config["world"]["width"],
        height=env_config["world"]["height"],
        fps=env_config["render"]["fps"],
        trail_length=env_config["render"]["trail_length"],
        show_currents=env_config["render"]["show_currents"]
    )
    
    # Create recorder
    recorder = EpisodeRecorder(
        output_dir="results/videos",
        fps=env_config["render"]["fps"],
        format="gif"
    )
    
    # Run evaluation episodes
    episode_stats = []
    
    print(f"Evaluating {algorithm} model: {model_path}")
    print(f"Running {n_episodes} episodes...")
    
    for episode in range(n_episodes):
        print(f"Episode {episode + 1}/{n_episodes}")
        
        # Reset recorder for new episode
        recorder.clear()
        
        # Run episode
        stats = run_episode(
            env=env,
            model=model,
            renderer=renderer,
            recorder=recorder,
            max_steps=env_config["world"]["max_steps"],
            render=render
        )
        
        # Save episode recording
        if record and not recorder.is_empty():
            episode_info = {
                "algorithm": algorithm,
                "episode_length": stats["episode_length"],
                "total_reward": stats["total_reward"]
            }
            video_path = recorder.save_episode(
                filename=f"eval_{algorithm.lower()}_ep_{episode + 1:03d}",
                episode_info=episode_info
            )
            stats["video_path"] = video_path
        
        episode_stats.append(stats)
        
        # Print episode summary
        print(f"  Reward: {stats['total_reward']:.2f}")
        print(f"  Length: {stats['episode_length']} steps")
        print(f"  Goal reached: {stats['goal_reached']}")
        print(f"  Final energy: {stats['final_energy']:.1f}")
        print(f"  Final distance: {stats['final_distance']:.1f}")
        print()
    
    # Print overall statistics
    print("=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    
    rewards = [stats["total_reward"] for stats in episode_stats]
    lengths = [stats["episode_length"] for stats in episode_stats]
    goals_reached = [stats["goal_reached"] for stats in episode_stats]
    
    # Extract additional metrics from episode stats
    final_energies = [stats.get("final_energy", 0) for stats in episode_stats]
    final_distances = [stats.get("final_distance", 0) for stats in episode_stats]
    
    # Calculate comprehensive metrics
    success_rate = np.mean(goals_reached) * 100
    avg_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    avg_survival_time = np.mean(lengths)
    std_survival_time = np.std(lengths)
    
    # Energy efficiency (energy used per episode)
    # Assuming initial energy is 100 and we track energy used
    avg_energy_used = np.mean([100 - e for e in final_energies])
    energy_efficiency = avg_energy_used / avg_survival_time if avg_survival_time > 0 else 0
    
    # Distance traveled (if available in stats)
    distances_traveled = [stats.get("distance_traveled", 0) for stats in episode_stats]
    avg_distance = np.mean(distances_traveled) if distances_traveled else 0
    
    # Collisions avoided (if available in stats)
    collisions_avoided = [stats.get("collisions_avoided", 0) for stats in episode_stats]
    avg_collisions_avoided = np.mean(collisions_avoided) if collisions_avoided else 0
    
    print(f"Success Rate: {success_rate:.1f}%")
    print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"Average Survival Time: {avg_survival_time:.1f} ± {std_survival_time:.1f} steps")
    print(f"Energy Efficiency: {energy_efficiency:.3f} energy/step")
    print(f"Average Distance Traveled: {avg_distance:.1f}")
    print(f"Average Collisions Avoided: {avg_collisions_avoided:.1f}")
    print(f"Best Reward: {np.max(rewards):.2f}")
    print(f"Worst Reward: {np.min(rewards):.2f}")
    print(f"Average Final Energy: {np.mean(final_energies):.1f}")
    print(f"Average Final Distance to Goal: {np.mean(final_distances):.1f}")
    
    # Return comprehensive statistics
    summary_stats = {
        "success_rate": success_rate,
        "avg_reward": avg_reward,
        "std_reward": std_reward,
        "avg_survival_time": avg_survival_time,
        "std_survival_time": std_survival_time,
        "energy_efficiency": energy_efficiency,
        "avg_distance_traveled": avg_distance,
        "avg_collisions_avoided": avg_collisions_avoided,
        "best_reward": np.max(rewards),
        "worst_reward": np.min(rewards),
        "avg_final_energy": np.mean(final_energies),
        "avg_final_distance": np.mean(final_distances)
    }
    
    return summary_stats
    
    # Clean up
    env.close()
    renderer.close()
    
    # Save evaluation results to JSON
    import json
    eval_dir = Path("results/runs/eval")
    eval_dir.mkdir(parents=True, exist_ok=True)
    
    # Save detailed results
    results_file = eval_dir / "evaluation_results.json"
    with open(results_file, 'w') as f:
        json.dump({
            "episode_stats": episode_stats,
            "summary": summary_stats
        }, f, indent=2)
    
    print(f"\nEvaluation results saved to: {results_file}")
    
    return episode_stats, summary_stats


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate OceanRL model")
    parser.add_argument(
        "--model", 
        type=str, 
        required=True,
        help="Path to trained model"
    )
    parser.add_argument(
        "--env-config", 
        type=str, 
        default="configs/env.yaml",
        help="Path to environment config"
    )
    parser.add_argument(
        "--episodes", 
        type=int, 
        default=5,
        help="Number of episodes to evaluate"
    )
    parser.add_argument(
        "--no-render", 
        action="store_true",
        help="Disable rendering"
    )
    parser.add_argument(
        "--no-record", 
        action="store_true",
        help="Disable video recording"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        return
    
    # Load environment configuration
    env_config = load_config(args.env_config)
    
    # Run evaluation
    result = evaluate_model(
        model_path=args.model,
        env_config=env_config,
        n_episodes=args.episodes,
        render=not args.no_render,
        record=not args.no_record,
        seed=args.seed
    )
    
    if isinstance(result, tuple):
        episode_stats, summary_stats = result
    else:
        episode_stats = result
        summary_stats = {}
    
    print("Evaluation completed!")


if __name__ == "__main__":
    main()
