"""
OceanRL Environment - A custom Gymnasium environment for underwater navigation.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional, List
import math

from .dynamics import CurrentField, apply_drag, apply_thrust


class Predator:
    """Predator entity that moves and can collide with agent."""
    def __init__(self, pos: np.ndarray, radius: float, speed: float, patrol_pattern: str = "noise"):
        self.pos = pos.copy()
        self.radius = radius
        self.speed = speed
        self.patrol_pattern = patrol_pattern
        self.vel = np.zeros(2, dtype=np.float32)
        self.noise_time = 0.0
        self.patrol_center = pos.copy()
        self.patrol_angle = 0.0
    
    def update(self, dt: float, width: int, height: int, agent_pos: Optional[np.ndarray] = None):
        """Update predator position based on patrol pattern - improved movement."""
        if self.patrol_pattern == "noise":
            # Perlin-like noise movement - faster and more visible
            self.noise_time += dt * 0.2  # Faster time progression
            angle = (math.sin(self.noise_time) + math.cos(self.noise_time * 1.3)) * math.pi
            self.vel = np.array([math.cos(angle), math.sin(angle)]) * self.speed
        elif self.patrol_pattern == "circle":
            # Circular patrol around center
            self.patrol_angle += dt * 0.8  # Faster rotation
            radius = 100.0
            self.pos[0] = self.patrol_center[0] + radius * math.cos(self.patrol_angle)
            self.pos[1] = self.patrol_center[1] + radius * math.sin(self.patrol_angle)
            # Update velocity for rendering
            self.vel = np.array([-math.sin(self.patrol_angle), math.cos(self.patrol_angle)]) * self.speed
            return
        elif self.patrol_pattern == "chase" and agent_pos is not None:
            # Chase agent - more aggressive
            direction = agent_pos - self.pos
            dist = np.linalg.norm(direction)
            if dist > 0:
                # Add some smoothing for better movement
                target_vel = (direction / dist) * self.speed
                self.vel = 0.7 * self.vel + 0.3 * target_vel  # Smooth transition
        else:
            # Random walk - more frequent direction changes
            if np.random.random() < 0.15:  # Change direction more often
                angle = np.random.uniform(0, 2 * math.pi)
                self.vel = np.array([math.cos(angle), math.sin(angle)]) * self.speed
        
        # Update position with velocity
        self.pos += self.vel * dt
        
        # Keep within bounds
        self.pos[0] = np.clip(self.pos[0], self.radius, width - self.radius)
        self.pos[1] = np.clip(self.pos[1], self.radius, height - self.radius)
        
        # Bounce off walls for more dynamic movement
        if self.pos[0] <= self.radius or self.pos[0] >= width - self.radius:
            self.vel[0] *= -0.8  # Bounce with some damping
        if self.pos[1] <= self.radius or self.pos[1] >= height - self.radius:
            self.vel[1] *= -0.8


class Food:
    """Food particle that can be consumed by agent."""
    def __init__(self, pos: np.ndarray, radius: float, energy_value: float):
        self.pos = pos.copy()
        self.radius = radius
        self.energy_value = energy_value
        self.consumed = False


class Obstacle:
    """Static obstacle (coral/rock) that agent should avoid."""
    def __init__(self, pos: np.ndarray, radius: float):
        self.pos = pos.copy()
        self.radius = radius


class PollutionZone:
    """Pollution zone that damages agent when inside."""
    def __init__(self, center: np.ndarray, radius: float, damage_rate: float):
        self.center = center.copy()
        self.radius = radius
        self.damage_rate = damage_rate


class OceanEnv(gym.Env):
    """
    OceanRL Environment: An underwater navigation task where an agent must
    reach a goal while managing energy and navigating through ocean currents.
    
    Observation Space:
        - Agent position (x, y) - normalized to [0, 1]
        - Agent velocity (vx, vy) - normalized to [-1, 1]
        - Agent energy - normalized to [0, 1]
        - Current at agent position (cx, cy) - normalized to [-1, 1]
        - Vector to goal (dx, dy) - normalized to [-1, 1]
        - Distance to goal - normalized to [0, 1]
    
    Action Space:
        - Continuous 2D thrust values in range [-1, 1]
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    
    def __init__(self, config: Optional[Dict[str, Any]] = None, render_mode: Optional[str] = None):
        """
        Initialize the Ocean environment.
        
        Args:
            config: Configuration dictionary. If None, uses default values.
            render_mode: Render mode ("human" or "rgb_array")
        """
        super().__init__()
        
        # Default configuration
        self.config = config or self._get_default_config()
        
        # Render mode
        self.render_mode = render_mode
        
        # Extract configuration parameters
        world_config = self.config["world"]
        agent_config = self.config["agent"]
        goal_config = self.config["goal"]
        current_config = self.config["currents"]
        reward_config = self.config["rewards"]
        
        # Entity configurations
        predator_config = self.config.get("predators", {})
        food_config = self.config.get("food", {})
        obstacle_config = self.config.get("obstacles", {})
        pollution_config = self.config.get("pollution", {})
        
        # World parameters
        self.width = world_config["width"]
        self.height = world_config["height"]
        self.max_steps = world_config["max_steps"]
        
        # Agent parameters
        self.agent_radius = agent_config["radius"]
        self.max_energy = agent_config["max_energy"]
        self.initial_energy = agent_config["initial_energy"]
        self.energy_decay_rate = agent_config["energy_decay_rate"]
        self.thrust_energy_cost = agent_config["thrust_energy_cost"]
        self.max_speed = agent_config["max_speed"]
        self.drag_coefficient = agent_config["drag_coefficient"]
        
        # Goal parameters
        self.goal_radius = goal_config["radius"]
        self.goal_spawn_min = goal_config["spawn_distance_min"]
        self.goal_spawn_max = goal_config["spawn_distance_max"]
        
        # Entity parameters
        self.predators_enabled = predator_config.get("enabled", True)
        self.predator_count = predator_config.get("count", 3)
        self.predator_radius = predator_config.get("radius", 15.0)
        self.predator_speed = predator_config.get("speed", 1.5)
        self.predator_patrol = predator_config.get("patrol_pattern", "noise")
        
        self.food_enabled = food_config.get("enabled", True)
        self.food_count = food_config.get("count", 5)
        self.food_radius = food_config.get("radius", 8.0)
        self.food_energy_value = food_config.get("energy_value", 20.0)
        self.food_respawn = food_config.get("respawn", True)
        
        self.obstacles_enabled = obstacle_config.get("enabled", True)
        self.obstacle_count = obstacle_config.get("count", 5)
        self.obstacle_radius = obstacle_config.get("radius", 20.0)
        self.obstacle_penalty = obstacle_config.get("penalty", -5.0)
        
        self.pollution_enabled = pollution_config.get("enabled", True)
        self.pollution_count = pollution_config.get("count", 2)
        self.pollution_radius = pollution_config.get("radius", 60.0)
        self.pollution_damage_rate = pollution_config.get("damage_rate", 0.5)
        
        # Entity lists
        self.predators: List[Predator] = []
        self.foods: List[Food] = []
        self.obstacles: List[Obstacle] = []
        self.pollution_zones: List[PollutionZone] = []
        
        # Episode statistics
        self.episode_stats = {
            "food_eaten": 0,
            "distance_traveled": 0.0,
            "energy_used": 0.0,
            "collisions_avoided": 0
        }
        
        # Reward parameters (using spec notation: α, β, γ, δ, ε, ζ, η, θ)
        self.alpha = reward_config.get("progress_reward", 1.0)  # Progress reward
        self.beta = reward_config.get("goal_reached", 100.0)     # Goal bonus
        self.gamma = reward_config.get("food_reward", 10.0)      # Food reward
        self.delta = reward_config.get("predator_penalty", -50.0)  # Predator penalty
        self.epsilon = reward_config.get("pollution_penalty", -10.0)  # Pollution penalty
        self.zeta = reward_config.get("energy_penalty", 0.1)     # Energy penalty coefficient
        self.eta = reward_config.get("time_penalty", 0.01)       # Time penalty
        self.theta = reward_config.get("survival_bonus", 0.1)    # Survival bonus
        
        # Legacy compatibility (for backward compatibility)
        self.goal_reward = self.beta
        self.energy_penalty = self.zeta
        self.time_penalty = self.eta
        self.progress_bonus = self.alpha
        self.collision_penalty = self.delta
        
        # Initialize current field
        if current_config["enabled"]:
            self.current_field = CurrentField(
                intensity=current_config["intensity"],
                scale=current_config["scale"],
                time_scale=current_config["time_scale"],
                seed=current_config["seed"]
            )
        else:
            self.current_field = None
        
        # Define observation and action spaces (12 dims: pos(2) + vel(2) + energy(1) + current(2) + goal_vec(2) + goal_dist(1) + predator_dist(1) + food_dist(1))
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(12,), dtype=np.float32
        )
        
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        
        # Initialize state variables
        self.agent_pos = np.zeros(2, dtype=np.float32)
        self.agent_vel = np.zeros(2, dtype=np.float32)
        self.agent_energy = self.initial_energy
        self.goal_pos = np.zeros(2, dtype=np.float32)
        self.step_count = 0
        self.previous_distance = 0.0
        
        # Rendering
        self.renderer = None
        if self.render_mode is not None:
            self._setup_renderer()
        
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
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
                "fps": 30, "trail_length": 200, "show_currents": False
            }
        }
    
    def _setup_renderer(self) -> None:
        """Setup the renderer based on render mode."""
        if self.render_mode in ["human", "rgb_array"]:
            from ..render.renderer_pygame import PygameRenderer
            
            render_config = self.config.get("render", {})
            self.renderer = PygameRenderer(
                width=self.width,
                height=self.height,
                fps=render_config.get("fps", 30),
                trail_length=render_config.get("trail_length", 200),
                show_currents=render_config.get("show_currents", False),
                render_mode=self.render_mode
            )
    
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed
            options: Additional options
            
        Returns:
            Initial observation and info dictionary
        """
        super().reset(seed=seed)
        
        # Reset state variables
        self.step_count = 0
        self.agent_energy = self.initial_energy
        
        # Place agent at center
        self.agent_pos = np.array([self.width / 2, self.height / 2], dtype=np.float32)
        self.agent_vel = np.zeros(2, dtype=np.float32)
        
        # Place goal at random position
        self._place_goal()
        
        # Spawn entities
        self._spawn_entities()
        
        # Reset episode statistics
        self.episode_stats = {
            "food_eaten": 0,
            "distance_traveled": 0.0,
            "energy_used": 0.0,
            "collisions_avoided": 0
        }
        
        # Calculate initial distance
        self.previous_distance = self._get_distance_to_goal()
        
        # Update current field time
        if self.current_field:
            self.current_field.time = 0.0
        
        # Reset renderer if available
        if self.renderer:
            self.renderer.reset_episode()
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: 2D thrust vector in range [-1, 1]
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        # Clip action to valid range
        action = np.clip(action, -1.0, 1.0)
        
        # Apply thrust
        thrust = action * 2.0  # Scale thrust
        self.agent_vel = apply_thrust(self.agent_vel, thrust, self.max_speed)
        
        # Apply drag
        self.agent_vel = apply_drag(self.agent_vel, self.drag_coefficient)
        
        # Apply ocean currents
        if self.current_field:
            current = np.array(self.current_field.get_current(
                self.agent_pos[0], self.agent_pos[1]
            ))
            self.agent_vel += current
            self.current_field.update_time(1.0)
        
        # Update position
        old_pos = self.agent_pos.copy()
        self.agent_pos += self.agent_vel
        
        # Keep agent within bounds
        self.agent_pos[0] = np.clip(self.agent_pos[0], 0, self.width)
        self.agent_pos[1] = np.clip(self.agent_pos[1], 0, self.height)
        
        # Update episode statistics
        self.episode_stats["distance_traveled"] += np.linalg.norm(self.agent_pos - old_pos)
        
        # Update predators (make them move!)
        dt = 1.0  # Time step
        for predator in self.predators:
            predator.update(dt, self.width, self.height, self.agent_pos)
        
        # Update energy (including pollution damage)
        thrust_magnitude = np.linalg.norm(action)
        energy_cost = self.energy_decay_rate + thrust_magnitude * self.thrust_energy_cost
        
        # Pollution damage
        if self._is_in_pollution_zone():
            energy_cost += self.pollution_damage_rate
        
        self.agent_energy = max(0, self.agent_energy - energy_cost)
        self.episode_stats["energy_used"] += energy_cost
        
        # Handle food collisions (returns count of food eaten)
        food_eaten_count = self._handle_food_collision()
        
        # Calculate reward (pass food_eaten_count to avoid double counting)
        reward = self._calculate_reward(action, food_eaten_count)
        
        # Check termination conditions
        terminated = (self._is_goal_reached() or 
                     self.agent_energy <= 0 or 
                     self._is_colliding_with_predator() or
                     self._is_colliding_with_obstacle())
        truncated = self.step_count >= self.max_steps
        
        # Update step count
        self.step_count += 1
        
        # Update previous distance for next step
        self.previous_distance = self._get_distance_to_goal()
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _place_goal(self) -> None:
        """Place goal at random position within spawn constraints."""
        max_attempts = 100
        for _ in range(max_attempts):
            # Generate random position
            angle = self.np_random.uniform(0, 2 * np.pi)
            distance = self.np_random.uniform(self.goal_spawn_min, self.goal_spawn_max)
            
            goal_x = self.agent_pos[0] + distance * np.cos(angle)
            goal_y = self.agent_pos[1] + distance * np.sin(angle)
            
            # Keep goal within bounds
            goal_x = np.clip(goal_x, self.goal_radius, self.width - self.goal_radius)
            goal_y = np.clip(goal_y, self.goal_radius, self.height - self.goal_radius)
            
            self.goal_pos = np.array([goal_x, goal_y], dtype=np.float32)
            
            # Check if goal is far enough from agent
            if self._get_distance_to_goal() >= self.goal_spawn_min:
                break
    
    def _spawn_entities(self) -> None:
        """Spawn all entities (predators, food, obstacles, pollution) randomly."""
        # Clear existing entities
        self.predators = []
        self.foods = []
        self.obstacles = []
        self.pollution_zones = []
        
        # Spawn predators
        if self.predators_enabled:
            for _ in range(self.predator_count):
                pos = self._get_random_spawn_position(self.predator_radius, avoid_agent=True)
                predator = Predator(pos, self.predator_radius, self.predator_speed, self.predator_patrol)
                self.predators.append(predator)
        
        # Spawn food particles
        if self.food_enabled:
            for _ in range(self.food_count):
                pos = self._get_random_spawn_position(self.food_radius, avoid_agent=True)
                food = Food(pos, self.food_radius, self.food_energy_value)
                self.foods.append(food)
        
        # Spawn obstacles
        if self.obstacles_enabled:
            for _ in range(self.obstacle_count):
                pos = self._get_random_spawn_position(self.obstacle_radius, avoid_agent=True)
                obstacle = Obstacle(pos, self.obstacle_radius)
                self.obstacles.append(obstacle)
        
        # Spawn pollution zones (randomly distributed across the map)
        if self.pollution_enabled:
            for _ in range(self.pollution_count):
                # Random position anywhere on map (not just one section)
                center_x = self.np_random.uniform(self.pollution_radius, self.width - self.pollution_radius)
                center_y = self.np_random.uniform(self.pollution_radius, self.height - self.pollution_radius)
                center = np.array([center_x, center_y], dtype=np.float32)
                pollution = PollutionZone(center, self.pollution_radius, self.pollution_damage_rate)
                self.pollution_zones.append(pollution)
    
    def _get_random_spawn_position(self, radius: float, avoid_agent: bool = False, min_distance: float = 50.0) -> np.ndarray:
        """Get a random spawn position that doesn't overlap with agent or goal."""
        max_attempts = 100
        for _ in range(max_attempts):
            x = self.np_random.uniform(radius, self.width - radius)
            y = self.np_random.uniform(radius, self.height - radius)
            pos = np.array([x, y], dtype=np.float32)
            
            # Check distance from agent
            if avoid_agent:
                dist_to_agent = np.linalg.norm(pos - self.agent_pos)
                if dist_to_agent < min_distance:
                    continue
            
            # Check distance from goal
            dist_to_goal = np.linalg.norm(pos - self.goal_pos)
            if dist_to_goal < min_distance:
                continue
            
            return pos
        
        # Fallback: return position anyway
        x = self.np_random.uniform(radius, self.width - radius)
        y = self.np_random.uniform(radius, self.height - radius)
        return np.array([x, y], dtype=np.float32)
    
    def _get_distance_to_goal(self) -> float:
        """Calculate distance from agent to goal."""
        return np.linalg.norm(self.agent_pos - self.goal_pos)
    
    def _is_goal_reached(self) -> bool:
        """Check if agent has reached the goal."""
        return self._get_distance_to_goal() <= self.goal_radius
    
    def _calculate_reward(self, action: np.ndarray, food_eaten_count: int = 0) -> float:
        """Calculate reward for current state with all entity interactions."""
        reward = 0.0
        
        # Progress reward (α * Δdistance_to_goal)
        current_distance = self._get_distance_to_goal()
        progress = self.previous_distance - current_distance
        reward += progress * self.alpha
        
        # Goal reached bonus (β)
        if self._is_goal_reached():
            reward += self.beta
        
        # Food reward (γ) - use passed count to avoid double counting
        reward += food_eaten_count * self.gamma
        
        # Predator penalty (δ)
        if self._is_colliding_with_predator():
            reward += self.delta
        
        # Pollution penalty (ε)
        if self._is_in_pollution_zone():
            reward += self.epsilon
        
        # Energy penalty (ζ * energy_loss)
        thrust_magnitude = np.linalg.norm(action)
        energy_cost = self.energy_decay_rate + thrust_magnitude * self.thrust_energy_cost
        if self._is_in_pollution_zone():
            energy_cost += self.pollution_damage_rate
        reward -= energy_cost * self.zeta  # Note: zeta is positive, so this is a penalty
        
        # Time penalty (η)
        reward -= self.eta
        
        # Survival bonus (θ)
        reward += self.theta
        
        # Obstacle collision penalty
        if self._is_colliding_with_obstacle():
            reward += self.obstacle_penalty
        
        return reward
    
    def _handle_food_collision(self) -> int:
        """Handle food collisions and return number of food eaten."""
        food_eaten = 0
        for food in self.foods:
            if food.consumed:
                continue
            
            dist = np.linalg.norm(self.agent_pos - food.pos)
            if dist < (self.agent_radius + food.radius):
                # Consume food
                food.consumed = True
                self.agent_energy = min(self.max_energy, self.agent_energy + food.energy_value)
                food_eaten += 1
                self.episode_stats["food_eaten"] += 1
                
                # Respawn food if enabled
                if self.food_respawn:
                    food.pos = self._get_random_spawn_position(self.food_radius, avoid_agent=True)
                    food.consumed = False
        
        return food_eaten
    
    def _is_colliding_with_predator(self) -> bool:
        """Check if agent is colliding with any predator."""
        for predator in self.predators:
            dist = np.linalg.norm(self.agent_pos - predator.pos)
            if dist < (self.agent_radius + predator.radius):
                return True
        return False
    
    def _is_colliding_with_obstacle(self) -> bool:
        """Check if agent is colliding with any obstacle."""
        for obstacle in self.obstacles:
            dist = np.linalg.norm(self.agent_pos - obstacle.pos)
            if dist < (self.agent_radius + obstacle.radius):
                return True
        return False
    
    def _is_in_pollution_zone(self) -> bool:
        """Check if agent is inside any pollution zone."""
        for pollution in self.pollution_zones:
            dist = np.linalg.norm(self.agent_pos - pollution.center)
            if dist < pollution.radius:
                return True
        return False
    
    def _get_nearest_predator_distance(self) -> float:
        """Get distance to nearest predator."""
        if not self.predators:
            return np.sqrt(self.width**2 + self.height**2)  # Max distance
        
        min_dist = float('inf')
        for predator in self.predators:
            dist = np.linalg.norm(self.agent_pos - predator.pos)
            min_dist = min(min_dist, dist)
        
        return min_dist
    
    def _get_nearest_food_distance(self) -> float:
        """Get distance to nearest unconsumed food."""
        if not self.foods:
            return np.sqrt(self.width**2 + self.height**2)  # Max distance
        
        min_dist = float('inf')
        for food in self.foods:
            if food.consumed:
                continue
            dist = np.linalg.norm(self.agent_pos - food.pos)
            min_dist = min(min_dist, dist)
        
        return min_dist if min_dist != float('inf') else np.sqrt(self.width**2 + self.height**2)
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation (11 dimensions)."""
        # Normalize position
        pos_norm = self.agent_pos / np.array([self.width, self.height])
        
        # Normalize velocity
        vel_norm = self.agent_vel / self.max_speed
        
        # Normalize energy
        energy_norm = self.agent_energy / self.max_energy
        
        # Get current at agent position
        if self.current_field:
            current = np.array(self.current_field.get_current(
                self.agent_pos[0], self.agent_pos[1]
            ))
            current_norm = current / self.current_field.intensity
        else:
            current_norm = np.zeros(2)
        
        # Vector to goal
        goal_vector = self.goal_pos - self.agent_pos
        goal_vector_norm = goal_vector / np.array([self.width, self.height])
        
        # Distance to goal (normalized)
        max_distance = np.sqrt(self.width**2 + self.height**2)
        distance_norm = self._get_distance_to_goal() / max_distance
        
        # Distance to nearest predator (normalized)
        predator_dist = self._get_nearest_predator_distance()
        predator_dist_norm = predator_dist / max_distance
        
        # Distance to nearest food (normalized)
        food_dist = self._get_nearest_food_distance()
        food_dist_norm = food_dist / max_distance
        
        observation = np.concatenate([
            pos_norm,           # 2D: agent position
            vel_norm,           # 2D: agent velocity
            [energy_norm],      # 1D: agent energy
            current_norm,       # 2D: current at position
            goal_vector_norm,   # 2D: vector to goal
            [distance_norm],    # 1D: distance to goal
            [predator_dist_norm], # 1D: distance to nearest predator
            [food_dist_norm]    # 1D: distance to nearest food
        ]).astype(np.float32)
        
        return observation
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information about the environment state."""
        # Convert entities to dictionaries for rendering
        predators_data = [
            {"pos": pred.pos.copy(), "radius": pred.radius, "vel": pred.vel.copy()}
            for pred in self.predators
        ]
        
        foods_data = [
            {"pos": food.pos.copy(), "radius": food.radius, "consumed": food.consumed}
            for food in self.foods
        ]
        
        obstacles_data = [
            {"pos": obs.pos.copy(), "radius": obs.radius}
            for obs in self.obstacles
        ]
        
        pollution_zones_data = [
            {"center": poll.center.copy(), "radius": poll.radius}
            for poll in self.pollution_zones
        ]
        
        return {
            "agent_pos": self.agent_pos.copy(),
            "agent_vel": self.agent_vel.copy(),
            "agent_energy": self.agent_energy,
            "goal_pos": self.goal_pos.copy(),
            "distance_to_goal": self._get_distance_to_goal(),
            "step_count": self.step_count,
            "goal_reached": self._is_goal_reached(),
            "energy_depleted": self.agent_energy <= 0,
            "predators": predators_data,
            "foods": foods_data,
            "obstacles": obstacles_data,
            "pollution_zones": pollution_zones_data,
            "episode_stats": self.episode_stats.copy()
        }
    
    def render(self):
        """Render the environment."""
        if self.renderer is None:
            raise RuntimeError("Renderer not initialized. Set render_mode when creating environment.")
        
        info = self._get_info()
        return self.renderer.render(
            agent_pos=self.agent_pos,
            agent_vel=self.agent_vel,
            agent_energy=self.agent_energy,
            goal_pos=self.goal_pos,
            current_field=self.current_field,
            info=info,
            reward=0.0  # Will be updated by the caller if needed
        )
    
    def close(self):
        """Clean up resources."""
        if self.renderer is not None:
            self.renderer.close()
