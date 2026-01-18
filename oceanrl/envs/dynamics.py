"""
Ocean dynamics and current field generation using Perlin noise.
"""

import numpy as np
from typing import Tuple, Optional
from perlin_noise import PerlinNoise


class CurrentField:
    """
    Generates smooth ocean current vectors using Perlin noise.
    
    This class creates a time-varying current field that affects agent movement
    in the ocean environment. Currents are generated using Perlin noise for
    smooth, realistic flow patterns.
    """
    
    def __init__(
        self,
        intensity: float = 0.3,
        scale: float = 50.0,
        time_scale: float = 0.01,
        seed: Optional[int] = None
    ):
        """
        Initialize the current field.
        
        Args:
            intensity: Maximum current strength (0.0 to 1.0)
            scale: Perlin noise scale (higher = smoother currents)
            time_scale: How fast currents change over time
            seed: Random seed for reproducible currents
        """
        self.intensity = intensity
        self.scale = scale
        self.time_scale = time_scale
        self.time = 0.0
        
        # Initialize Perlin noise generators for x and y components
        if seed is not None:
            np.random.seed(seed)
        
        # Use different seeds for x and y components to avoid correlation
        self.noise_x = PerlinNoise(octaves=4, seed=seed)
        self.noise_y = PerlinNoise(octaves=4, seed=seed + 1 if seed is not None else None)
    
    def get_current(self, x: float, y: float) -> Tuple[float, float]:
        """
        Get the current vector at a specific position.
        
        Args:
            x: X coordinate
            y: Y coordinate
            
        Returns:
            Tuple of (vx, vy) current velocity components
        """
        # Normalize coordinates by scale
        nx = x / self.scale
        ny = y / self.scale
        nt = self.time * self.time_scale
        
        # Generate noise values for x and y components
        # Add time component for time-varying currents
        vx = self.noise_x([nx, ny, nt])
        vy = self.noise_y([nx, ny, nt])
        
        # Scale by intensity
        vx *= self.intensity
        vy *= self.intensity
        
        return vx, vy
    
    def update_time(self, dt: float) -> None:
        """
        Update the time for time-varying currents.
        
        Args:
            dt: Time step
        """
        self.time += dt
    
    def get_current_field(
        self, 
        width: int, 
        height: int, 
        resolution: int = 20
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a grid of current vectors for visualization.
        
        Args:
            width: World width
            height: World height
            resolution: Grid resolution (higher = more detailed)
            
        Returns:
            Tuple of (X, Y) coordinate arrays and (U, V) velocity arrays
        """
        x = np.linspace(0, width, resolution)
        y = np.linspace(0, height, resolution)
        X, Y = np.meshgrid(x, y)
        
        U = np.zeros_like(X)
        V = np.zeros_like(Y)
        
        for i in range(resolution):
            for j in range(resolution):
                vx, vy = self.get_current(X[i, j], Y[i, j])
                U[i, j] = vx
                V[i, j] = vy
        
        return X, Y, U, V


def apply_drag(velocity: np.ndarray, drag_coefficient: float) -> np.ndarray:
    """
    Apply drag force to velocity.
    
    Args:
        velocity: Current velocity vector
        drag_coefficient: Drag coefficient (0.0 to 1.0)
        
    Returns:
        Velocity after applying drag
    """
    return velocity * drag_coefficient


def apply_thrust(
    velocity: np.ndarray, 
    thrust: np.ndarray, 
    max_speed: float
) -> np.ndarray:
    """
    Apply thrust to velocity with speed limiting.
    
    Args:
        velocity: Current velocity vector
        thrust: Thrust vector to apply
        max_speed: Maximum allowed speed
        
    Returns:
        New velocity after applying thrust
    """
    new_velocity = velocity + thrust
    
    # Limit speed
    speed = np.linalg.norm(new_velocity)
    if speed > max_speed:
        new_velocity = new_velocity / speed * max_speed
    
    return new_velocity
