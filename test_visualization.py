"""
Test script to verify the visualization system works correctly.
"""

import numpy as np
from oceanrl.envs.ocean_env import OceanEnv
from oceanrl.utils.seeding import set_seed
from oceanrl.utils.record import record_random_episode
from omegaconf import OmegaConf


def test_human_rendering():
    """Test human rendering mode."""
    print("Testing human rendering mode...")
    
    # Set seed
    set_seed(42)
    
    # Create environment with human render mode
    env = OceanEnv(render_mode="human")
    
    # Reset environment
    obs, info = env.reset()
    print(f"Environment created with render mode: {env.render_mode}")
    print(f"Initial observation shape: {obs.shape}")
    
    # Run a few steps
    for step in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Render
        env.render()
        
        if step % 5 == 0:
            print(f"Step {step}: Reward={reward:.2f}, Energy={info['agent_energy']:.1f}")
        
        if terminated or truncated:
            break
    
    # Clean up
    env.close()
    print("Human rendering test completed!")


def test_rgb_array_rendering():
    """Test rgb_array rendering mode."""
    print("Testing rgb_array rendering mode...")
    
    # Set seed
    set_seed(42)
    
    # Create environment with rgb_array render mode
    env = OceanEnv(render_mode="rgb_array")
    
    # Reset environment
    obs, info = env.reset()
    print(f"Environment created with render mode: {env.render_mode}")
    
    # Run a few steps and capture frames
    frames = []
    for step in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Render and capture frame
        frame = env.render()
        if frame is not None:
            frames.append(frame)
            print(f"Step {step}: Captured frame with shape {frame.shape}")
        
        if terminated or truncated:
            break
    
    # Clean up
    env.close()
    print(f"RGB array rendering test completed! Captured {len(frames)} frames.")


def test_video_recording():
    """Test video recording functionality."""
    print("Testing video recording...")
    
    # Load environment configuration
    config = OmegaConf.load("configs/env.yaml")
    
    try:
        # Record a short random episode
        video_path = record_random_episode(
            env_config=config,
            output_path="results/videos/test_episode.gif",
            max_steps=50,
            fps=15,
            format="gif"
        )
        print(f"Video recorded successfully: {video_path}")
    except Exception as e:
        print(f"Video recording failed: {e}")


def test_renderer_features():
    """Test specific renderer features."""
    print("Testing renderer features...")
    
    # Set seed
    set_seed(42)
    
    # Create environment with current visualization enabled
    config = {
        "world": {"width": 800, "height": 600, "max_steps": 1000},
        "agent": {
            "radius": 8, "max_energy": 100.0, "initial_energy": 100.0,
            "energy_decay_rate": 0.1, "thrust_energy_cost": 0.5,
            "max_speed": 5.0, "drag_coefficient": 0.95
        },
        "goal": {"radius": 15, "spawn_distance_min": 100, "spawn_distance_max": 300},
        "currents": {
            "enabled": True, "intensity": 0.3, "scale": 50.0,
            "time_scale": 0.01, "seed": 42
        },
        "rewards": {
            "goal_reached": 100.0, "energy_penalty": -0.01,
            "time_penalty": -0.001, "progress_bonus": 1.0,
            "collision_penalty": -10.0
        },
        "render": {
            "fps": 30, "trail_length": 200, "show_currents": True
        }
    }
    
    env = OceanEnv(config=config, render_mode="human")
    
    # Reset environment
    obs, info = env.reset()
    
    # Run a few steps to test trail and current visualization
    for step in range(20):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Render
        env.render()
        
        if step % 10 == 0:
            print(f"Step {step}: Testing trail and current visualization")
        
        if terminated or truncated:
            break
    
    # Clean up
    env.close()
    print("Renderer features test completed!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        test_type = sys.argv[1]
        if test_type == "human":
            test_human_rendering()
        elif test_type == "rgb":
            test_rgb_array_rendering()
        elif test_type == "video":
            test_video_recording()
        elif test_type == "features":
            test_renderer_features()
        else:
            print("Unknown test type. Use: human, rgb, video, or features")
    else:
        print("Running all visualization tests...")
        print("=" * 50)
        
        test_rgb_array_rendering()
        print()
        
        test_video_recording()
        print()
        
        print("=" * 50)
        print("All tests completed!")
        print("Note: Human rendering test requires manual interaction.")
        print("Run 'python test_visualization.py human' to test live visualization.")
