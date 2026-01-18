
import argparse
import os
import sys
import yaml
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
from stable_baselines3 import SAC, PPO, TD3
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

# Add project root to path
sys.path.append(os.getcwd())

from oceanrl.envs.ocean_env import OceanEnv

def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def create_model(algo_name: str, env: OceanEnv, config: Dict[str, Any], seed: int, log_dir: str):
    algo_params = config.get(algo_name.lower(), {})
    
    # Filter out non-algo params and convert types
    valid_params = {}
    for k, v in algo_params.items():
        if k == "algorithm":
            continue
        # Convert scientific notation strings to float
        if isinstance(v, str):
            try:
                if "e" in v or "." in v:
                    valid_params[k] = float(v)
                else:
                    valid_params[k] = int(v)
            except ValueError:
                valid_params[k] = v
        else:
            valid_params[k] = v
    
    if algo_name == "SAC":
        return SAC("MlpPolicy", env, seed=seed, tensorboard_log=log_dir, verbose=1, **valid_params)
    elif algo_name == "PPO":
        return PPO("MlpPolicy", env, seed=seed, tensorboard_log=log_dir, verbose=1, **valid_params)
    elif algo_name == "TD3":
        return TD3("MlpPolicy", env, seed=seed, tensorboard_log=log_dir, verbose=1, **valid_params)
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")

def main():
    parser = argparse.ArgumentParser(description="Run OceanRL Baseline Experiments")
    parser.add_argument("--algo", type=str, required=True, choices=["SAC", "PPO", "TD3"], help="Algorithm to train")
    parser.add_argument("--seed", type=int, default=1, help="Random seed (1-5 for scientific rigor)")
    parser.add_argument("--env-config", type=str, default="experiments/configs/baseline_env.yaml", help="Path to env config")
    parser.add_argument("--algo-config", type=str, default="experiments/configs/baseline_algos.yaml", help="Path to algo config")
    parser.add_argument("--experiment-tag", type=str, default="baseline", help="Tag for specific experiment run (e.g. baseline, no_energy)")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total timesteps")
    
    args = parser.parse_args()
    
    # Paths
    env_conf = load_config(args.env_config)
    algo_conf = load_config(args.algo_config)
    
    # Setup Experiment Directory Structure
    # Format: results/<experiment_tag>/<algo>/seed_<seed>
    base_dir = Path("results") / args.experiment_tag / args.algo / f"seed_{args.seed}"
    base_dir.mkdir(parents=True, exist_ok=True)
    
    model_dir = base_dir / "models"
    log_dir = base_dir / "logs"
    eval_log_dir = base_dir / "eval_logs"
    
    model_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)
    eval_log_dir.mkdir(exist_ok=True)

    # Set Reproducibility
    set_random_seed(args.seed)
    
    # Create Environments
    # Train Env
    train_env = OceanEnv(env_conf)
    train_env = Monitor(train_env, filename=str(log_dir / "train.monitor.csv"))
    
    # Eval Env (Deterministic seed different from train to test generalization)
    eval_env_conf = env_conf.copy()
    eval_env_conf['currents']['seed'] = env_conf['currents']['seed'] + 100 # Different noise pattern
    eval_env = OceanEnv(eval_env_conf)
    eval_env = Monitor(eval_env, filename=str(eval_log_dir / "eval.monitor.csv"))

    # Create Model
    model = create_model(args.algo, train_env, algo_conf, args.seed, str(log_dir))
    
    # Callbacks
    total_timesteps = args.timesteps if args.timesteps else algo_conf["training"]["total_timesteps"]
    eval_freq = algo_conf["training"]["eval_freq"]
    n_eval_episodes = algo_conf["training"]["n_eval_episodes"]
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir),
        log_path=str(eval_log_dir),
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=algo_conf["training"]["save_freq"],
        save_path=str(model_dir),
        name_prefix="ckpt"
    )

    print(f"--- Starting Experiment: {args.experiment_tag} ---")
    print(f"Algorithm: {args.algo} | Seed: {args.seed}")
    print(f"Timesteps: {total_timesteps}")
    print(f"Output Directory: {base_dir}")
    
    # Train
    model.learn(total_timesteps=total_timesteps, callback=[eval_callback, checkpoint_callback])
    
    # Save Final Model
    model.save(str(model_dir / "final_model"))
    print("Training Complete.")
    
    train_env.close()
    eval_env.close()

if __name__ == "__main__":
    main()
