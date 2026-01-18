"""
Episode recording utilities for saving GIF/MP4 videos.
"""

import numpy as np
import imageio
from typing import List, Optional, Union, Dict, Any
import os
from pathlib import Path


class EpisodeRecorder:
    """
    Records environment episodes as video files.
    
    Supports both GIF and MP4 formats using imageio.
    """
    
    def __init__(
        self,
        output_dir: str = "results/videos",
        fps: int = 30,
        format: str = "gif"
    ):
        """
        Initialize the episode recorder.
        
        Args:
            output_dir: Directory to save videos
            fps: Frames per second for output video
            format: Output format ("gif" or "mp4")
        """
        self.output_dir = Path(output_dir)
        self.fps = fps
        self.format = format.lower()
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Current episode frames
        self.frames: List[np.ndarray] = []
        
        # Episode counter
        self.episode_count = 0
    
    def add_frame(self, frame: np.ndarray) -> None:
        """
        Add a frame to the current episode.
        
        Args:
            frame: RGB array frame from environment
        """
        # Ensure frame is in correct format
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8)
        
        self.frames.append(frame.copy())
    
    def save_episode(
        self, 
        filename: Optional[str] = None,
        episode_info: Optional[dict] = None
    ) -> str:
        """
        Save the current episode as a video file.
        
        Args:
            filename: Custom filename. If None, auto-generates name.
            episode_info: Additional info to include in filename
            
        Returns:
            Path to saved video file
        """
        if not self.frames:
            raise ValueError("No frames to save")
        
        # Generate filename if not provided
        if filename is None:
            filename = self._generate_filename(episode_info)
        
        # Ensure correct file extension
        if not filename.endswith(f".{self.format}"):
            filename += f".{self.format}"
        
        filepath = self.output_dir / filename
        
        # Save video
        try:
            if self.format == "gif":
                imageio.mimsave(
                    filepath,
                    self.frames,
                    fps=self.fps,
                    loop=0  # Infinite loop
                )
            elif self.format == "mp4":
                imageio.mimsave(
                    filepath,
                    self.frames,
                    fps=self.fps,
                    codec='libx264',
                    quality=8
                )
            else:
                raise ValueError(f"Unsupported format: {self.format}")
            
            print(f"Episode saved to: {filepath}")
            
        except Exception as e:
            print(f"Error saving episode: {e}")
            raise
        
        # Clear frames for next episode
        self.clear()
        
        return str(filepath)
    
    def _generate_filename(self, episode_info: Optional[dict] = None) -> str:
        """
        Generate filename for episode.
        
        Args:
            episode_info: Additional info to include in filename
            
        Returns:
            Generated filename
        """
        self.episode_count += 1
        
        filename_parts = [f"episode_{self.episode_count:04d}"]
        
        if episode_info:
            # Add algorithm name if available
            if "algorithm" in episode_info:
                filename_parts.append(episode_info["algorithm"])
            
            # Add episode length if available
            if "episode_length" in episode_info:
                filename_parts.append(f"len_{episode_info['episode_length']}")
            
            # Add reward if available
            if "total_reward" in episode_info:
                reward = episode_info["total_reward"]
                filename_parts.append(f"reward_{reward:.1f}")
        
        return "_".join(filename_parts)
    
    def clear(self) -> None:
        """Clear current episode frames."""
        self.frames = []
    
    def get_frame_count(self) -> int:
        """
        Get number of frames in current episode.
        
        Returns:
            Number of frames
        """
        return len(self.frames)
    
    def is_empty(self) -> bool:
        """
        Check if recorder has any frames.
        
        Returns:
            True if no frames recorded
        """
        return len(self.frames) == 0


def record_episode(
    env,
    model=None,
    output_path: str = "results/videos/episode.gif",
    max_steps: int = 1000,
    fps: int = 30,
    format: str = "gif",
    random_actions: bool = False
) -> str:
    """
    Record a single episode with a trained model or random actions.
    
    Args:
        env: Environment instance (must have render_mode="rgb_array")
        model: Trained model (if None, uses random actions)
        output_path: Path to save video
        max_steps: Maximum steps per episode
        fps: Frames per second
        format: Output format ("gif" or "mp4")
        random_actions: If True, use random actions instead of model
        
    Returns:
        Path to saved video
    """
    # Ensure environment is in rgb_array mode
    if env.render_mode != "rgb_array":
        raise ValueError("Environment must be in rgb_array mode for recording")
    
    recorder = EpisodeRecorder(
        output_dir=os.path.dirname(output_path),
        fps=fps,
        format=format
    )
    
    obs, _ = env.reset()
    done = False
    step_count = 0
    total_reward = 0.0
    
    print(f"Recording episode...")
    
    while not done and step_count < max_steps:
        # Get action
        if model is not None and not random_actions:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = env.action_space.sample()
        
        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        
        # Render and record frame
        frame = env.render()
        if frame is not None:
            recorder.add_frame(frame)
        
        step_count += 1
        
        # Print progress
        if step_count % 100 == 0:
            print(f"  Step {step_count}: Reward={reward:.2f}, Total={total_reward:.1f}")
    
    # Save episode
    episode_info = {
        "episode_length": step_count,
        "total_reward": total_reward,
        "algorithm": "random" if (model is None or random_actions) else "trained"
    }
    
    video_path = recorder.save_episode(
        filename=os.path.basename(output_path),
        episode_info=episode_info
    )
    
    print(f"Episode recorded: {video_path}")
    print(f"  Steps: {step_count}")
    print(f"  Total reward: {total_reward:.2f}")
    print(f"  Goal reached: {info.get('goal_reached', False)}")
    
    return video_path


def record_random_episode(
    env_config: Dict[str, Any],
    output_path: str = "results/videos/random_episode.gif",
    max_steps: int = 300,
    fps: int = 30,
    format: str = "gif"
) -> str:
    """
    Record a random episode for demonstration purposes.
    
    Args:
        env_config: Environment configuration
        output_path: Path to save video
        max_steps: Maximum steps per episode
        fps: Frames per second
        format: Output format ("gif" or "mp4")
        
    Returns:
        Path to saved video
    """
    from ..envs.ocean_env import OceanEnv
    
    # Create environment in rgb_array mode
    env = OceanEnv(config=env_config, render_mode="rgb_array")
    
    try:
        return record_episode(
            env=env,
            model=None,
            output_path=output_path,
            max_steps=max_steps,
            fps=fps,
            format=format,
            random_actions=True
        )
    finally:
        env.close()
