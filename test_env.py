"""
Simple test script to verify the OceanRL environment works correctly.
"""

import numpy as np
from omegaconf import OmegaConf
from oceanrl.envs.ocean_env import OceanEnv
from oceanrl.utils.seeding import set_seed


def test_environment():
    """Test the Ocean environment with random actions."""
    print("Testing OceanRL Environment...")
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Load config
    try:
        config = OmegaConf.load("configs/env.yaml")
    except:
        print("Using default config")
        config = None
    
    # Create environment with rendering
    env = OceanEnv(config=config, render_mode="human")
    
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Reset environment
    obs, info = env.reset()
    print(f"Initial observation shape: {obs.shape}")
    print(f"Initial observation: {obs}")
    print(f"Initial info keys: {list(info.keys())}")
    print(f"Number of predators: {len(info.get('predators', []))}")
    print(f"Number of food particles: {len(info.get('foods', []))}")
    print(f"Number of obstacles: {len(info.get('obstacles', []))}")
    print(f"Number of pollution zones: {len(info.get('pollution_zones', []))}")
    
    # Run a few steps with random actions
    total_reward = 0.0
    for step in range(200):
        # Random action
        action = env.action_space.sample()
        
        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        # Render
        env.render()
        
        if step % 20 == 0:
            print(f"Step {step}: Reward={reward:.3f}, Total={total_reward:.2f}, "
                  f"Energy={info['agent_energy']:.1f}, "
                  f"Distance={info['distance_to_goal']:.1f}, "
                  f"Food eaten={info.get('episode_stats', {}).get('food_eaten', 0)}")
        
        if terminated or truncated:
            print(f"Episode ended at step {step}")
            if terminated:
                if info.get('goal_reached'):
                    print("  -> Goal reached!")
                elif info.get('energy_depleted'):
                    print("  -> Energy depleted!")
                else:
                    print("  -> Terminated (predator collision?)")
            else:
                print("  -> Truncated (max steps)")
            break
    
    # Print final statistics
    print("\n" + "="*50)
    print("EPISODE STATISTICS")
    print("="*50)
    episode_stats = info.get('episode_stats', {})
    print(f"Total reward: {total_reward:.2f}")
    print(f"Steps: {step + 1}")
    print(f"Distance traveled: {episode_stats.get('distance_traveled', 0):.1f}")
    print(f"Energy used: {episode_stats.get('energy_used', 0):.1f}")
    print(f"Food eaten: {episode_stats.get('food_eaten', 0)}")
    print(f"Collisions avoided: {episode_stats.get('collisions_avoided', 0)}")
    
    # Clean up
    env.close()
    
    print("\nEnvironment test completed successfully!")
    print("\nNote: Press C, P, B, K keys to toggle rendering layers:")
    print("  C - Toggle currents visualization")
    print("  P - Toggle predators")
    print("  B - Toggle bubbles")
    print("  K - Toggle caustic light overlay")


if __name__ == "__main__":
    test_environment()
