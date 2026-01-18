"""
Training script for OceanRL environment using Stable-Baselines3.
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
from stable_baselines3 import SAC, PPO, TD3, DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from omegaconf import OmegaConf

from oceanrl.envs.ocean_env import OceanEnv
from oceanrl.utils.seeding import set_seed


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    return OmegaConf.load(config_path)


def create_environment(config: Dict[str, Any], seed: int = 0) -> OceanEnv:
    """
    Create and configure the Ocean environment.
    
    Args:
        config: Environment configuration
        seed: Random seed
        
    Returns:
        Configured environment
    """
    env = OceanEnv(config)
    env = Monitor(env, filename=None)  # Monitor for logging
    return env


def create_model(
    algorithm: str,
    env: OceanEnv,
    config: Dict[str, Any],
    tensorboard_log: str
) -> Any:
    """
    Create a Stable-Baselines3 model.
    
    Args:
        algorithm: Algorithm name (SAC, PPO, TD3, DQN)
        env: Environment instance
        config: Algorithm configuration
        tensorboard_log: TensorBoard log directory
        
    Returns:
        Configured model
    """
    algo_config = config.get(algorithm.lower(), {})
    
    if algorithm.upper() == "SAC":
        return SAC(
            "MlpPolicy",
            env,
            learning_rate=algo_config.get("learning_rate", 3e-4),
            buffer_size=algo_config.get("buffer_size", 100000),
            learning_starts=algo_config.get("learning_starts", 1000),
            batch_size=algo_config.get("batch_size", 256),
            tau=algo_config.get("tau", 0.005),
            gamma=algo_config.get("gamma", 0.99),
            train_freq=algo_config.get("train_freq", 1),
            gradient_steps=algo_config.get("gradient_steps", 1),
            ent_coef=algo_config.get("ent_coef", "auto"),
            target_update_interval=algo_config.get("target_update_interval", 1),
            target_entropy=algo_config.get("target_entropy", "auto"),
            use_sde=algo_config.get("use_sde", False),
            sde_sample_freq=algo_config.get("sde_sample_freq", -1),
            use_sde_at_warmup=algo_config.get("use_sde_at_warmup", False),
            tensorboard_log=tensorboard_log,
            verbose=1
        )
    
    elif algorithm.upper() == "PPO":
        return PPO(
            "MlpPolicy",
            env,
            learning_rate=algo_config.get("learning_rate", 3e-4),
            n_steps=algo_config.get("n_steps", 2048),
            batch_size=algo_config.get("batch_size", 64),
            n_epochs=algo_config.get("n_epochs", 10),
            gamma=algo_config.get("gamma", 0.99),
            gae_lambda=algo_config.get("gae_lambda", 0.95),
            clip_range=algo_config.get("clip_range", 0.2),
            ent_coef=algo_config.get("ent_coef", 0.0),
            vf_coef=algo_config.get("vf_coef", 0.5),
            max_grad_norm=algo_config.get("max_grad_norm", 0.5),
            use_sde=algo_config.get("use_sde", False),
            sde_sample_freq=algo_config.get("sde_sample_freq", -1),
            use_sde_at_warmup=algo_config.get("use_sde_at_warmup", False),
            tensorboard_log=tensorboard_log,
            verbose=1
        )
    
    elif algorithm.upper() == "TD3":
        return TD3(
            "MlpPolicy",
            env,
            learning_rate=algo_config.get("learning_rate", 1e-3),
            buffer_size=algo_config.get("buffer_size", 100000),
            learning_starts=algo_config.get("learning_starts", 1000),
            batch_size=algo_config.get("batch_size", 100),
            tau=algo_config.get("tau", 0.005),
            gamma=algo_config.get("gamma", 0.99),
            train_freq=algo_config.get("train_freq", 1),
            gradient_steps=algo_config.get("gradient_steps", 1),
            policy_delay=algo_config.get("policy_delay", 2),
            target_policy_noise=algo_config.get("target_policy_noise", 0.2),
            target_noise_clip=algo_config.get("target_noise_clip", 0.5),
            use_sde=algo_config.get("use_sde", False),
            sde_sample_freq=algo_config.get("sde_sample_freq", -1),
            use_sde_at_warmup=algo_config.get("use_sde_at_warmup", False),
            tensorboard_log=tensorboard_log,
            verbose=1
        )
    
    elif algorithm.upper() == "DQN":
        # Note: DQN requires discrete action space, but OceanRL uses continuous actions.
        # This will raise an error. Consider using SAC, PPO, or TD3 instead.
        # If you want to use DQN, you would need to discretize the action space first.
        raise ValueError(
            "DQN does not support continuous action spaces. "
            "OceanRL uses continuous actions. Please use SAC, PPO, or TD3 instead."
        )
    
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train OceanRL agent")
    parser.add_argument(
        "--algo", 
        type=str, 
        default="SAC",
        choices=["SAC", "PPO", "TD3"],
        help="Algorithm to use (Note: DQN not supported for continuous actions)"
    )
    parser.add_argument(
        "--env-config", 
        type=str, 
        default="configs/env.yaml",
        help="Path to environment config"
    )
    parser.add_argument(
        "--algo-config", 
        type=str, 
        default="configs/algo.yaml",
        help="Path to algorithm config"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--timesteps", 
        type=int, 
        default=None,
        help="Number of training timesteps (overrides config)"
    )
    parser.add_argument(
        "--eval-freq", 
        type=int, 
        default=None,
        help="Evaluation frequency (overrides config)"
    )
    
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Load configurations
    env_config = load_config(args.env_config)
    algo_config = load_config(args.algo_config)
    
    # Override algorithm if specified
    if args.algo:
        algo_config["algorithm"] = args.algo
    
    # Override timesteps if specified
    if args.timesteps:
        algo_config["training"]["total_timesteps"] = args.timesteps
    
    # Override eval frequency if specified
    if args.eval_freq:
        algo_config["training"]["eval_freq"] = args.eval_freq
    
    # Create directories
    model_dir = Path(algo_config["model"]["save_path"])
    model_dir.mkdir(parents=True, exist_ok=True)
    
    tensorboard_log = algo_config["logging"]["tensorboard_log"]
    Path(tensorboard_log).mkdir(parents=True, exist_ok=True)
    
    # Create environment
    env = create_environment(env_config, args.seed)
    
    # Create evaluation environment
    eval_env = create_environment(env_config, args.seed + 1)
    
    # Create model
    algorithm = algo_config["algorithm"]
    model = create_model(
        algorithm,
        env,
        algo_config,
        tensorboard_log
    )
    
    # Setup callbacks
    training_config = algo_config["training"]
    
    # Stop training if reward threshold is reached
    stop_callback = StopTrainingOnRewardThreshold(
        reward_threshold=90.0,  # Goal reward is 100
        verbose=1
    )
    
    # Evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir),
        log_path=str(Path(tensorboard_log) / "eval"),
        eval_freq=training_config["eval_freq"],
        n_eval_episodes=training_config["n_eval_episodes"],
        deterministic=True,
        render=False,
        verbose=1,
        callback_on_new_best=stop_callback
    )
    
    # Train model
    print(f"Training {algorithm} for {training_config['total_timesteps']} timesteps...")
    print(f"Model will be saved to: {model_dir}")
    print(f"TensorBoard logs: {tensorboard_log}")
    
    model.learn(
        total_timesteps=training_config["total_timesteps"],
        callback=eval_callback
    )
    
    # Save final model
    final_model_path = model_dir / f"{algorithm.lower()}_oceanrl_{training_config['total_timesteps']}_steps"
    model.save(str(final_model_path))
    print(f"Final model saved to: {final_model_path}")
    
    # Clean up
    env.close()
    eval_env.close()
    
    print("Training completed!")


if __name__ == "__main__":
    main()
