#!/usr/bin/env python3
"""
Interactive episode viewer for OceanRL environment.
Run this to watch the agent navigate through the ocean environment.
"""

import numpy as np
import pygame
import time
from oceanrl.envs.ocean_env import OceanEnv
from oceanrl.utils.seeding import set_seed

def watch_episode(max_steps=200, fps=30):
    """
    Watch a full episode of the OceanRL environment.
    
    Args:
        max_steps: Maximum number of steps to run
        fps: Frames per second for rendering
    """
    print("🌊 Starting OceanRL Episode Viewer")
    print("=" * 50)
    
    # Set seed for reproducible results
    set_seed(42)
    
    # Create environment with human rendering
    env = OceanEnv(render_mode="human")
    
    # Reset environment
    obs, info = env.reset()
    goal_dist = info.get('goal_distance', 0)
    agent_energy = info.get('agent_energy', 0)
    agent_pos = info.get('agent_pos', [0, 0])
    print(f"🎯 Goal spawned at distance: {goal_dist:.1f}")
    print(f"🐟 Agent starting energy: {agent_energy:.1f}")
    print(f"📍 Agent position: ({agent_pos[0]:.1f}, {agent_pos[1]:.1f})")
    print("\n🎮 Controls:")
    print("   - Watch the blue fish agent navigate to the green goal")
    print("   - Press ESC or close window to exit early")
    print("   - The episode will end when goal is reached or max steps reached")
    print("\n" + "=" * 50)
    
    # Episode statistics
    total_reward = 0.0
    step_count = 0
    start_time = time.time()
    
    # Main episode loop
    try:
        for step in range(max_steps):
            # Sample random action (you could replace this with a trained policy)
            action = env.action_space.sample()
            
            # Take step
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Update statistics
            total_reward += reward
            step_count += 1
            
            # Print progress every 20 steps
            if step % 20 == 0:
                energy = info.get('agent_energy', 0)
                goal_dist = info.get('goal_distance', 0)
                print(f"Step {step:3d}: Reward={reward:6.2f}, Total={total_reward:7.2f}, "
                      f"Energy={energy:5.1f}, Goal Dist={goal_dist:6.1f}")
            
            # Render the environment
            env.render()
            
            # Check for episode end
            if terminated:
                print(f"\n🎉 GOAL REACHED! Episode completed in {step + 1} steps")
                print(f"🏆 Final reward: {total_reward:.2f}")
                break
            elif truncated:
                print(f"\n⏰ Episode truncated after {step + 1} steps (max steps reached)")
                print(f"🏆 Final reward: {total_reward:.2f}")
                break
            
            # Control frame rate
            time.sleep(1.0 / fps)
            
    except KeyboardInterrupt:
        print(f"\n⏹️  Episode interrupted by user after {step_count} steps")
        print(f"🏆 Final reward: {total_reward:.2f}")
    
    # Final statistics
    end_time = time.time()
    duration = end_time - start_time
    
    print("\n" + "=" * 50)
    print("📊 Episode Summary:")
    print(f"   Steps taken: {step_count}")
    print(f"   Total reward: {total_reward:.2f}")
    print(f"   Average reward: {total_reward/step_count:.3f}")
    print(f"   Duration: {duration:.1f} seconds")
    print(f"   Final energy: {info.get('agent_energy', 'unknown'):.1f}")
    print("=" * 50)
    
    # Clean up
    env.close()
    print("👋 Episode viewer closed. Thanks for watching!")

if __name__ == "__main__":
    import sys
    
    # Parse command line arguments
    max_steps = 200
    fps = 30
    
    if len(sys.argv) > 1:
        try:
            max_steps = int(sys.argv[1])
        except ValueError:
            print("Invalid max_steps argument. Using default: 200")
    
    if len(sys.argv) > 2:
        try:
            fps = int(sys.argv[2])
        except ValueError:
            print("Invalid fps argument. Using default: 30")
    
    print(f"Starting episode with max_steps={max_steps}, fps={fps}")
    watch_episode(max_steps, fps)
