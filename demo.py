"""
Demo script to showcase the OceanRL environment with live visualization.
"""

import pygame
import numpy as np
from oceanrl.envs.ocean_env import OceanEnv
from oceanrl.utils.seeding import set_seed


def random_episode_demo():
    """Run a random episode with live visualization."""
    print("OceanRL Random Episode Demo")
    print("Watch the agent navigate with random actions")
    print("Press ESC to quit, R to reset")
    
    # Set seed
    set_seed(42)
    
    # Create environment with human render mode
    env = OceanEnv(render_mode="human")
    
    # Reset environment
    obs, info = env.reset()
    
    # Pygame event loop
    clock = pygame.time.Clock()
    running = True
    step_count = 0
    max_steps = 300
    
    print(f"Running episode for up to {max_steps} steps...")
    
    while running and step_count < max_steps:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    # Reset environment
                    obs, info = env.reset()
                    step_count = 0
                    print("Environment reset!")
        
        # Random action
        action = env.action_space.sample()
        
        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Render
        env.render()
        
        step_count += 1
        
        # Print progress every 50 steps
        if step_count % 50 == 0:
            print(f"Step {step_count}: Reward={reward:.2f}, Energy={info['agent_energy']:.1f}, "
                  f"Distance={info['distance_to_goal']:.1f}")
        
        # Check if episode ended
        if terminated or truncated:
            print(f"Episode ended at step {step_count}!")
            print(f"Final reward: {reward:.2f}")
            print(f"Goal reached: {info['goal_reached']}")
            break
        
        clock.tick(30)
    
    # Clean up
    env.close()
    pygame.quit()
    
    print("Demo completed!")


def manual_control_demo():
    """Allow manual control of the agent using arrow keys."""
    print("OceanRL Manual Control Demo")
    print("Use arrow keys (WASD) to control the agent")
    print("Press ESC to quit, R to reset")
    
    # Set seed
    set_seed(42)
    
    # Create environment with human render mode
    env = OceanEnv(render_mode="human")
    
    # Reset environment
    obs, info = env.reset()
    
    # Pygame event loop
    clock = pygame.time.Clock()
    running = True
    
    while running:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    # Reset environment
                    obs, info = env.reset()
                    print("Environment reset!")
        
        # Get keyboard input
        keys = pygame.key.get_pressed()
        action = np.array([0.0, 0.0], dtype=np.float32)
        
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            action[0] -= 1.0
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            action[0] += 1.0
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            action[1] -= 1.0
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            action[1] += 1.0
        
        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Render
        env.render()
        
        # Check if episode ended
        if terminated or truncated:
            print(f"Episode ended! Final reward: {reward:.2f}")
            obs, info = env.reset()
        
        clock.tick(30)
    
    # Clean up
    env.close()
    pygame.quit()
    
    print("Demo completed!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "manual":
        manual_control_demo()
    else:
        random_episode_demo()
