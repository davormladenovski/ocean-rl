
import sys
import os
import pygame
import numpy as np
from stable_baselines3 import SAC
from oceanrl.envs.ocean_env import OceanEnv
from experiments.train_baselines import load_config

def capture_screenshots():
    # Load config
    config = load_config("experiments/configs/baseline_env.yaml")
    
    # Ensure render config is set for high quality
    config["render"]["fps"] = 30
    config["render"]["show_currents"] = True
    
    # Create env with render capability
    # Use rgb_array to avoid opening a window, but we can still access the internal screen surface
    env = OceanEnv(config, render_mode="rgb_array")
    
    # Load model
    model_path = "results/baseline/SAC/seed_1/models/best_model.zip"
    print(f"Loading model from {model_path}...")
    try:
        model = SAC.load(model_path)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    obs, _ = env.reset(seed=1)
    
    # Directory for screenshots
    output_dir = "results/screenshots"
    os.makedirs(output_dir, exist_ok=True)
    
    steps = 0
    captured_events = {
        "start": False,
        "near_predator": False,
        "near_food": False,
        "near_goal": False,
        "trajectory": False
    }
    
    print("Starting simulation to capture screenshots...")
    
    # Run simulation
    while steps < 1000:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        
        # Render frame
        env.render()
        
        # Access renderer screen directly
        screen = env.renderer.screen
        
        # 1. Capture Start
        if steps == 5 and not captured_events["start"]:
            pygame.image.save(screen, f"{output_dir}/01_start.png")
            captured_events["start"] = True
            print("Captured Start")
            
        # 2. Capture Near Predator
        predator_dist = info.get("predator_dist_raw", 1000) # Need raw dist?
        # Check manually
        min_pred_dist = env.unwrapped._get_nearest_predator_distance()
        if min_pred_dist < 40 and not captured_events["near_predator"]:
            pygame.image.save(screen, f"{output_dir}/03_predator_encounter.png")
            captured_events["near_predator"] = True
            print("Captured Predator Encounter")
            
        # 3. Capture Near Food
        min_food_dist = env.unwrapped._get_nearest_food_distance()
        if min_food_dist < 30 and not captured_events["near_food"]:
            pygame.image.save(screen, f"{output_dir}/04_food_foraging.png")
            captured_events["near_food"] = True
            print("Captured Food Foraging")
            
        # 4. Capture Trajectory (mid-episode)
        if steps == 200 and not captured_events["trajectory"]:
            pygame.image.save(screen, f"{output_dir}/02_trajectory.png")
            captured_events["trajectory"] = True
            print("Captured Trajectory")
            
        # 5. Capture Near Goal
        goal_dist = info["distance_to_goal"]
        if goal_dist < 40 and not captured_events["near_goal"]:
            pygame.image.save(screen, f"{output_dir}/05_goal_approach.png")
            captured_events["near_goal"] = True
            print("Captured Goal Approach")
            
        if done or truncated:
            obs, _ = env.reset()
        
        steps += 1
        
        # Stop if all captured
        if all(captured_events.values()):
            print("All events captured!")
            break
            
    env.close()
    print("Screenshot capture complete.")

if __name__ == "__main__":
    capture_screenshots()
