
import argparse
import os
import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List

from stable_baselines3 import SAC, PPO, TD3

# Add project root to path
sys.path.append(os.getcwd())

from oceanrl.envs.ocean_env import OceanEnv

def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def evaluate_episode(env: OceanEnv, model: Any) -> Dict[str, Any]:
    """Run a single evaluation episode and return metrics."""
    obs, _ = env.reset()
    done = False
    truncated = False
    total_reward = 0
    steps = 0
    
    start_energy = env.unwrapped.agent_energy
    
    while not (done or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        
    return {
        "reward": total_reward,
        "steps": steps,
        "success": info.get("goal_reached", False),
        "energy_consumed": start_energy - env.unwrapped.agent_energy,
        "final_energy": env.unwrapped.agent_energy,
        "distance_to_goal": info.get("distance_to_goal", 0)
    }

def main():
    parser = argparse.ArgumentParser(description="OceanRL Robustness Evaluation")
    parser.add_argument("--model-path", type=str, required=True, help="Path to trained model zip")
    parser.add_argument("--algo", type=str, required=True, choices=["SAC", "PPO", "TD3"], help="Algorithm used")
    parser.add_argument("--env-config", type=str, default="experiments/configs/baseline_env.yaml", help="Base config")
    parser.add_argument("--condition", type=str, default="baseline", 
                        choices=["baseline", "high_currents", "dense_predators", "scarce_food", "all"],
                        help="Robustness condition to test")
    parser.add_argument("--episodes", type=int, default=20, help="Episodes per condition")
    parser.add_argument("--seed", type=int, default=100, help="Evaluation seed")
    parser.add_argument("--output", type=str, default="results/robustness.csv", help="Output file")
    
    args = parser.parse_args()
    
    # Load base config
    base_config = load_config(args.env_config)
    
    # Load Model
    print(f"Loading {args.algo} model from {args.model_path}...")
    # Stable Baselines3 adds .zip automatically if not present, but if present it might duplicate
    # We strip .zip from the path just to be safe if SB3 behaves weirdly, or check if file exists
    model_path = args.model_path
    if model_path.endswith(".zip"):
        model_path = model_path[:-4]
        
    if args.algo == "SAC":
        model = SAC.load(model_path)
    elif args.algo == "PPO":
        model = PPO.load(model_path)
    elif args.algo == "TD3":
        model = TD3.load(model_path)
    
    # Define Conditions
    conditions = []
    if args.condition == "all":
        conditions = ["baseline", "high_currents", "dense_predators", "scarce_food"]
    else:
        conditions = [args.condition]
        
    results = []
    
    for cond in conditions:
        print(f"--- Testing Condition: {cond} ---")
        
        # Modify Config based on condition
        config = base_config.copy()
        
        if cond == "high_currents":
            config['currents']['intensity'] = 1.0  # Very strong currents
            config['currents']['scale'] = 20.0     # More turbulent
        elif cond == "dense_predators":
            config['predators']['count'] = 6       # Double predators
            config['predators']['speed'] = 2.5     # Faster predators
        elif cond == "scarce_food":
            config['food']['count'] = 2            # Very little food
            config['food']['respawn'] = False
        
        # Run Evaluation
        # We assume clean environment recreation for each condition
        env = OceanEnv(config)
        
        for i in range(args.episodes):
            # Seed episode for reproducibility within condition
            np.random.seed(args.seed + i)
            env.reset(seed=args.seed + i)
            
            metrics = evaluate_episode(env, model)
            metrics["condition"] = cond
            metrics["episode"] = i
            metrics["algo"] = args.algo
            results.append(metrics)
            
            if (i+1) % 5 == 0:
                print(f"  Episode {i+1}/{args.episodes}: Reward={metrics['reward']:.1f}, Success={metrics['success']}")
        
        env.close()

    # Save Results
    df = pd.DataFrame(results)
    
    # Check if header exists for appending
    file_exists = os.path.isfile(args.output)
    df.to_csv(args.output, mode='a', header=not file_exists, index=False)
    
    print(f"Evaluation complete. Results saved to {args.output}")
    
    # Print Summary
    summary = df.groupby(["condition", "algo"]).agg({
        "reward": ["mean", "std"],
        "success": "mean",
        "energy_consumed": "mean"
    })
    print("\n--- Summary ---")
    print(summary)

if __name__ == "__main__":
    main()
