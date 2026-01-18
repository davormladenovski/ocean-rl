"""
Pygame-based renderer for OceanRL environment.
"""

import numpy as np
import pygame
from typing import List, Tuple, Optional, Dict, Any, Union
import math
import random
from .asset_manager import AssetManager, EnvironmentDecorator


class PygameRenderer:
    """
    Pygame-based renderer for the Ocean environment.
    
    Provides both human display and rgb_array output for recording.
    Supports real-time visualization with trail tracking, HUD, and current field display.
    """
    
    def __init__(
        self,
        width: int = 800,
        height: int = 600,
        fps: int = 30,
        trail_length: int = 200,
        show_currents: bool = True,
        render_mode: str = "human"
    ):
        """
        Initialize the renderer.
        
        Args:
            width: Screen width
            height: Screen height
            fps: Frames per second
            trail_length: Length of agent trail (default 200)
            show_currents: Whether to show current field visualization
            render_mode: "human" for live window or "rgb_array" for array output
        """
        self.width = width
        self.height = height
        self.fps = fps
        self.trail_length = trail_length
        self.show_currents = show_currents
        self.render_mode = render_mode
        
        # Coherent color palette
        self.colors = {
            "ocean": (30, 80, 150),        # Soft ocean blue
            "agent": (100, 255, 255),      # Bright cyan
            "agent_trail": (80, 200, 220), # Soft cyan trail
            "goal": (0, 255, 100),         # Bright green
            "goal_outline": (255, 255, 255), # White outline
            "food": (255, 255, 0),         # Bright yellow
            "predator": (180, 40, 40),     # Dark red
            "pollution": (40, 20, 60),      # Dark purple
            "obstacle": (139, 90, 43),     # Brown
            "current": (255, 255, 150),    # Light yellow
            "text": (255, 255, 255),       # White text
            "hud_bg": (0, 0, 0, 200),      # Semi-transparent black
            "energy_high": (100, 255, 100), # Green energy
            "energy_low": (255, 100, 100),  # Red energy
        }
        
        # Initialize pygame
        pygame.init()
        
        # Set display mode FIRST (required before loading images)
        if self.render_mode == "human":
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption("OceanRL Environment")
        else:
            # For rgb_array mode, set a hidden video mode and create an off-screen surface
            # Use 32-bit depth to ensure alpha channel handling works correctly
            pygame.display.set_mode((width, height), pygame.HIDDEN | pygame.SHOWN, 32)
            self.screen = pygame.Surface((width, height), flags=pygame.SRCALPHA)
            # Fill with opaque color immediately to effectively make it a canvas
            self.screen.fill((255, 255, 255, 255))
        
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 18)
        
        # Agent trail
        self.agent_trail: List[Tuple[float, float]] = []
        
        # Current field visualization
        self.current_grid_size = 20
        
        # HUD state
        self.current_step = 0
        self.current_reward = 0.0
        self.episode_reward = 0.0
        
        # Asset management (NOW that display mode is set, assets can load)
        self.asset_manager = AssetManager()
        self.environment_decorator = None  # Initialize lazily after pygame is set up
        
        # Agent sprite selection (deferred until assets are loaded)
        self.agent_sprite_name = None
        self.goal_sprite_name = "fish_red"  # Use fish_red for goal
        
        # Animation state
        self.animation_time = 0.0
        
        # Layer visibility toggles (C=currents, P=predators, B=bubbles, K=caustics)
        self.show_currents_layer = show_currents
        self.show_predators_layer = True
        self.show_bubbles_layer = True
        self.show_caustics_layer = True
        
        # Static background surface - REMOVED usage of cached surface to fix black screen issue
        self.background_surface = None 
        
        # Caustic light overlay (pre-generated)
        
        # Caustic light overlay (pre-generated)
        self.caustic_surface = None
        self._generate_caustic_overlay()
    
    def _draw_background_direct(self) -> None:
        """Draw background layers directly to screen every frame."""
        self._ensure_environment_decorator()
        
        # 1. Fill base color (Absolute fallback)
        self.screen.fill((30, 80, 150))
        
        # 2. Draw Deep Water Background
        water_bg = self.asset_manager.get_sprite("water_background")
        if water_bg:
            # Force opaque rendering for the background base
            scaled_bg = self.asset_manager.get_scaled_sprite("water_background", self.width, self.height)
            if scaled_bg:
                # Disable alpha blending for this blit to force overwrite
                self.screen.blit(scaled_bg, (0, 0))
        
        # 3. Draw Rocks Background (behind sand)
        rocks_bg = self.asset_manager.get_sprite("roks_background")
        if rocks_bg:
             # Scale to full width, maintain aspect ratio
             w = rocks_bg.get_width()
             h = rocks_bg.get_height()
             new_h = int(h * (self.width / w))
             # Use get_scaled_sprite for caching if possible, but distinct args
             key = f"roks_bg_{self.width}_{new_h}"
             # Manual scaling for now to ensure it works
             scaled = pygame.transform.scale(rocks_bg, (self.width, new_h))
             self.screen.blit(scaled, (0, self.height - new_h))

        # 4. Draw Seabed (Sand)
        seabed_bg = self.asset_manager.get_sprite("bottom_sand_background")
        if seabed_bg:
             w = seabed_bg.get_width()
             h = seabed_bg.get_height()
             new_h = int(h * (self.width / w))
             scaled = pygame.transform.scale(seabed_bg, (self.width, new_h))
             self.screen.blit(scaled, (0, self.height - new_h))
        
        # 5. Draw static decorations
        self._draw_static_decorations_direct()

    def _draw_static_decorations_direct(self) -> None:
        """Draw static decorative elements directly to screen."""
        self._ensure_environment_decorator()
        seaweed_positions, rock_positions, _ = self.environment_decorator.get_decorations()
        
        # Draw Seaweed
        for x, y, sprite_name in seaweed_positions:
            sprite = self.asset_manager.get_sprite(sprite_name)
            if sprite:
                rect = sprite.get_rect()
                rect.midbottom = (int(x), int(y))
                self.screen.blit(sprite, rect)
                
        # Draw Rocks
        for x, y, sprite_name in rock_positions:
            sprite = self.asset_manager.get_sprite(sprite_name)
            if sprite:
                # Re-calculate random scale deterministically or assume asset manager handles it? 
                # For direct draw, we might want to cache these or just draw simple for now.
                # Use raw sprite for now to avoid complexity
                rect = sprite.get_rect()
                rect.midbottom = (int(x), int(y))
                self.screen.blit(sprite, rect)
    
    def _draw_static_seabed(self) -> None:
        """Seabed is now drawn in _build_static_background using bottom_sand_background.png"""
        # Seabed drawing moved to main background builder
        pass
    
    def _draw_static_background_seaweed(self) -> None:
        """Background seaweed drawing removed - using main background assets instead"""
        pass
    
    def _draw_static_background_rocks(self) -> None:
        """Background rocks drawing removed - using roks_background.png and background_rock_a.png instead"""
        pass
    
    def _draw_static_decorations(self) -> None:
        """Draw static decorative elements (rocks, seaweed) from the environment decorator."""
        self._ensure_environment_decorator()
        seaweed_positions, rock_positions, _ = self.environment_decorator.get_decorations()
        
        # Draw Seaweed
        for x, y, sprite_name in seaweed_positions:
            sprite = self.asset_manager.get_sprite(sprite_name)
            if sprite:
                rect = sprite.get_rect()
                rect.midbottom = (int(x), int(y))
                self.background_surface.blit(sprite, rect)
                
        # Draw Rocks
        for x, y, sprite_name in rock_positions:
            sprite = self.asset_manager.get_sprite(sprite_name)
            if sprite:
                # Randomize size slightly
                scale = random.uniform(0.8, 1.2)
                w = int(sprite.get_width() * scale)
                h = int(sprite.get_height() * scale)
                scaled = pygame.transform.scale(sprite, (w, h))
                rect = scaled.get_rect()
                rect.midbottom = (int(x), int(y))
                self.background_surface.blit(scaled, rect)
    
    def _ensure_environment_decorator(self) -> None:
        """Ensure environment decorator is initialized."""
        if self.environment_decorator is None:
            self.environment_decorator = EnvironmentDecorator(self.asset_manager, self.width, self.height)
    
    def _ensure_agent_sprite(self) -> None:
        """Ensure agent sprite is selected."""
        if self.agent_sprite_name is None:
            self.agent_sprite_name = self._select_agent_sprite()
    
    def _select_agent_sprite(self) -> str:
        """Select a fish sprite for the agent - use fish_blue by default."""
        # Use fish_blue for agent
        if self.asset_manager.get_sprite("fish_blue"):
            return "fish_blue"
        # Fallback to any available fish
        fish_sprites = list(self.asset_manager.get_fish_sprites().keys())
        if fish_sprites:
            return fish_sprites[0]
        return "fish_blue"
    
    def render(
        self,
        agent_pos: np.ndarray,
        agent_vel: np.ndarray,
        agent_energy: float,
        goal_pos: np.ndarray,
        current_field: Optional[Any] = None,
        info: Optional[Dict[str, Any]] = None,
        reward: float = 0.0
    ) -> Union[np.ndarray, None]:
        """
        Render the environment.
        
        Args:
            agent_pos: Agent position
            agent_vel: Agent velocity
            agent_energy: Agent energy level
            goal_pos: Goal position
            current_field: Current field for visualization
            info: Additional environment info
            current_field: Current field for visualization
            info: Additional environment info
            reward: Current step reward
            
        Returns:
            RGB array of the rendered frame (for rgb_array mode) or None (for human mode)
        """
        # Update HUD state
        if info:
            self.current_step = info.get("step_count", 0)
        self.current_reward = reward
        self.episode_reward += reward
        
        # Handle keyboard input for layer toggles
        if self.render_mode == "human":
            self._handle_keyboard_input()
        
        # Update animation time
        self.animation_time += 1.0 / self.fps
        
        # Draw background layers DIRECTLY
        self._draw_background_direct()
        
        # Draw caustic light overlay FIRST (subtle, in background)
        if self.show_caustics_layer:
            self._draw_caustic_overlay()
        
        # Draw pollution zones (dynamic entities) - behind other entities
        if info and "pollution_zones" in info:
            self._draw_pollution_zones(info["pollution_zones"])
        
        # Draw obstacles (dynamic entities from environment) - behind moving entities
        if info and "obstacles" in info:
            self._draw_obstacles(info["obstacles"])
        
        # Draw current field if enabled
        if self.show_currents_layer and current_field is not None:
            self._draw_current_field(current_field)
        
        # Draw dynamic bubbles (if enabled)
        # Draw dynamic bubbles (if enabled)
        if self.show_bubbles_layer:
            self._ensure_environment_decorator()
            self.environment_decorator.update_bubbles(self.animation_time)
            self._draw_bubbles()
        
        # Draw food particles - clearly visible
        if info and "foods" in info:
            self._draw_food_particles(info["foods"])
        
        # Draw predators - clearly visible
        if self.show_predators_layer and info and "predators" in info:
            self._draw_predators(info["predators"])
        
        # Update agent trail
        self._update_trail(agent_pos)
        
        # Draw agent trail (simple, direct drawing)
        self._draw_trail()
        
        # Draw goal - clearly visible with strong green glow
        self._draw_goal(goal_pos)
        
        # Draw agent - on top, clearly visible
        self._draw_agent(agent_pos, agent_vel)
        
        # Draw HUD
        self._draw_hud(agent_energy, info)
        
        # Handle display based on render mode
        if self.render_mode == "human":
            pygame.display.flip()
            self.clock.tick(self.fps)
            return None
        else:
            # Return RGB array for recording
            return self._get_rgb_array()
    
    def _draw_bubbles(self) -> None:
        """Draw animated bubbles only."""
        self._ensure_environment_decorator()
        _, _, bubble_positions = self.environment_decorator.get_decorations()
        
        for x, y, sprite_name, time_offset in bubble_positions:
            sprite = self.asset_manager.get_sprite(sprite_name)
            if sprite:
                bubble_size = 20 + int(4 * math.sin(time_offset + self.animation_time * 2))
                scaled_sprite = self.asset_manager.get_scaled_sprite(sprite_name, bubble_size, bubble_size)
                if scaled_sprite:
                    # Simple semi-transparent bubble
                    alpha_surface = pygame.Surface(scaled_sprite.get_size(), pygame.SRCALPHA)
                    alpha_surface.blit(scaled_sprite, (0, 0))
                    alpha_surface.set_alpha(100)
                    self.screen.blit(alpha_surface, (int(x - bubble_size//2), int(y - bubble_size//2)))
    
    def _update_trail(self, agent_pos: np.ndarray) -> None:
        """Update agent trail."""
        self.agent_trail.append((float(agent_pos[0]), float(agent_pos[1])))
        
        # Limit trail length
        if len(self.agent_trail) > self.trail_length:
            self.agent_trail.pop(0)
    
    def _draw_trail(self) -> None:
        """Draw agent trail - simple, direct drawing without per-segment surfaces."""
        if len(self.agent_trail) < 2:
            return
        
        # Draw trail directly on screen with simple fading
        for i in range(len(self.agent_trail) - 1):
            # Fade from recent (bright) to old (dim)
            alpha_ratio = (i + 1) / len(self.agent_trail)
            # Simple 1-2px line, soft cyan
            start_pos = self.agent_trail[i]
            end_pos = self.agent_trail[i + 1]
            
            # Use simple line drawing - no per-segment surfaces
            # Adjust color brightness based on age
            brightness = int(150 + 105 * alpha_ratio)
            color = (80, brightness, brightness)
            pygame.draw.line(self.screen, color, start_pos, end_pos, 2)
    
    def _draw_ocean_background(self) -> None:
        """Draw the ocean background - now just blits static surface."""
        # This is now just a blit of pre-built background
        self.screen.blit(self.background_surface, (0, 0))
    
    def _draw_agent(self, agent_pos: np.ndarray, agent_vel: np.ndarray) -> None:
        """Draw the agent using actual fish sprite with clear visibility."""
        self._ensure_agent_sprite()
        sprite = self.asset_manager.get_sprite(self.agent_sprite_name)
        
        # Calculate angle for rotation
        angle = 0.0
        if np.linalg.norm(agent_vel) > 0.1:
            angle = math.degrees(math.atan2(agent_vel[1], agent_vel[0]))
        
        if sprite:
            # Use original sprite size, scale appropriately
            original_width = sprite.get_width()
            original_height = sprite.get_height()
            # Scale to good visible size
            scale_factor = 1.2
            scaled_sprite = self.asset_manager.get_scaled_sprite(
                self.agent_sprite_name,
                int(original_width * scale_factor),
                int(original_height * scale_factor)
            )
            if scaled_sprite:
                # Rotate sprite based on velocity direction
                if np.linalg.norm(agent_vel) > 0.1:
                    rotated_sprite = pygame.transform.rotate(scaled_sprite, -angle)
                else:
                    rotated_sprite = scaled_sprite
                
                # No glow - clean sprite only
                # Draw main agent sprite (centered)
                sprite_rect = rotated_sprite.get_rect(center=(int(agent_pos[0]), int(agent_pos[1])))
                self.screen.blit(rotated_sprite, sprite_rect)
        else:
            # Fallback: Draw clean fish shape
            pygame.draw.ellipse(
                self.screen,
                self.colors["agent"],
                (int(agent_pos[0] - 18), int(agent_pos[1] - 10), 36, 20)
            )
            # Tail
            tail_points = [
                (int(agent_pos[0] - 18), int(agent_pos[1])),
                (int(agent_pos[0] - 26), int(agent_pos[1] - 6)),
                (int(agent_pos[0] - 26), int(agent_pos[1] + 6))
            ]
            pygame.draw.polygon(self.screen, (80, 220, 255), tail_points)
            # Eye
            pygame.draw.circle(self.screen, (255, 255, 255), (int(agent_pos[0] + 6), int(agent_pos[1] - 3)), 3)
            pygame.draw.circle(self.screen, (0, 0, 0), (int(agent_pos[0] + 8), int(agent_pos[1] - 3)), 2)
            # Clean outline
            pygame.draw.ellipse(
                self.screen,
                (255, 255, 255),
                (int(agent_pos[0] - 18), int(agent_pos[1] - 10), 36, 20),
                2
            )
    
    def _draw_goal(self, goal_pos: np.ndarray) -> None:
        """Draw the goal using fish_red sprite - clean, visible."""
        # Use fish_red for goal
        goal_sprite_name = "fish_red"
        sprite = self.asset_manager.get_sprite(goal_sprite_name)
        
        if sprite:
            # Use original sprite size, scale appropriately
            original_width = sprite.get_width()
            original_height = sprite.get_height()
            size_w = int(original_width * 1.5)
            size_h = int(original_height * 1.5)
            scaled_sprite = self.asset_manager.get_scaled_sprite(goal_sprite_name, size_w, size_h)
            if scaled_sprite:
                # Draw goal sprite (centered) - NO CIRCLES, just clean sprite
                sprite_rect = scaled_sprite.get_rect(center=(int(goal_pos[0]), int(goal_pos[1])))
                self.screen.blit(scaled_sprite, sprite_rect)
        else:
            # Fallback: Simple green circle
            pygame.draw.circle(self.screen, self.colors["goal"], (int(goal_pos[0]), int(goal_pos[1])), 30)
    
    def _draw_food_particles(self, foods: List[Dict[str, Any]]) -> None:
        """Draw food particles using fish_orange and fish_pink sprites with floating animation."""
        # Use fish_orange and fish_pink for food
        food_sprite_names = ["fish_orange", "fish_pink"]
        food_sprite_idx = 0
        
        for food in foods:
            if food.get("consumed", False):
                continue
            
            base_pos = food["pos"]
            
            # Add subtle floating/bobbing animation
            float_offset_x = 2 * math.sin(self.animation_time * 2 + food_sprite_idx)
            float_offset_y = 3 * math.cos(self.animation_time * 1.5 + food_sprite_idx)
            pos = base_pos + np.array([float_offset_x, float_offset_y])
            
            # Glow effect
            glow_radius = 12 + 2 * math.sin(self.animation_time * 5 + food_sprite_idx)
            # Create a glow surface
            glow_surf = pygame.Surface((int(glow_radius*2), int(glow_radius*2)), pygame.SRCALPHA)
            pygame.draw.circle(glow_surf, (255, 255, 100, 100), (int(glow_radius), int(glow_radius)), int(glow_radius))
            pygame.draw.circle(glow_surf, (255, 255, 200, 150), (int(glow_radius), int(glow_radius)), int(glow_radius*0.6))
            self.screen.blit(glow_surf, (int(pos[0] - glow_radius), int(pos[1] - glow_radius)))
            
            # Use fish sprite for food
            food_sprite_name = food_sprite_names[food_sprite_idx % len(food_sprite_names)]
            food_sprite = self.asset_manager.get_sprite(food_sprite_name)
            food_sprite_idx += 1
            
            if food_sprite:
                # Use original sprite size
                # Draw food sprite (centered) - clean sprite with animation
                sprite_rect = food_sprite.get_rect(center=(int(pos[0]), int(pos[1])))
                self.screen.blit(food_sprite, sprite_rect)
            else:
                # Fallback: Simple yellow circle
                pygame.draw.circle(self.screen, self.colors["food"], (int(pos[0]), int(pos[1])), 8)
    
    def _draw_predators(self, predators: List[Dict[str, Any]]) -> None:
        """Draw predators using fish_grey, fish_grey_long_a, fish_grey_long_b, fish_brown sprites."""
        # Use proper fish sprites for predators
        predator_sprite_names = ["fish_grey", "fish_grey_long_a", "fish_grey_long_b", "fish_brown"]
        predator_idx = 0
        
        for predator in predators:
            pos = predator["pos"]
            vel = predator.get("vel", np.array([0.0, 0.0]))
            
            # Select predator sprite from available ones
            predator_sprite_name = predator_sprite_names[predator_idx % len(predator_sprite_names)]
            predator_sprite = self.asset_manager.get_sprite(predator_sprite_name)
            predator_idx += 1
            
            if predator_sprite:
                # Calculate angle for rotation based on velocity
                angle = 0.0
                if np.linalg.norm(vel) > 0.1:
                    angle = math.degrees(math.atan2(vel[1], vel[0]))
                
                # Scale larger for predators (1.5x)
                original_width = predator_sprite.get_width()
                original_height = predator_sprite.get_height()
                size_w = int(original_width * 1.5)
                size_h = int(original_height * 1.5)
                scaled_sprite = self.asset_manager.get_scaled_sprite(predator_sprite_name, size_w, size_h)
                
                if scaled_sprite:
                    # Rotate sprite based on velocity direction
                    if np.linalg.norm(vel) > 0.1:
                        rotated_sprite = pygame.transform.rotate(scaled_sprite, -angle)
                    else:
                        rotated_sprite = scaled_sprite
                    
                    # DANGER GLOW for predators
                    glow_radius = max(size_w, size_h) // 2 + 10
                    glow_surf = pygame.Surface((int(glow_radius*2), int(glow_radius*2)), pygame.SRCALPHA)
                    # Red pulsating glow
                    alpha = 100 + 50 * math.sin(self.animation_time * 4)
                    color = (255, 50, 50, int(alpha))
                    pygame.draw.circle(glow_surf, color, (int(glow_radius), int(glow_radius)), int(glow_radius))
                    self.screen.blit(glow_surf, (int(pos[0] - glow_radius), int(pos[1] - glow_radius)))

                    # Draw predator sprite (centered) - clean sprite
                    sprite_rect = rotated_sprite.get_rect(center=(int(pos[0]), int(pos[1])))
                    self.screen.blit(rotated_sprite, sprite_rect)
            else:
                # Fallback: Simple grey circle
                pygame.draw.circle(self.screen, (100, 100, 100), (int(pos[0]), int(pos[1])), 15)
    
    def _draw_obstacles(self, obstacles: List[Dict[str, Any]]) -> None:
        """Draw obstacles using rock_a and rock_b sprites."""
        # Use rock_a and rock_b for obstacles
        rock_sprite_names = ["rock_a", "rock_b"]
        rock_idx = 0
        
        for obstacle in obstacles:
            pos = obstacle["pos"]
            radius = obstacle["radius"]
            
            # Use rock sprite
            rock_sprite_name = rock_sprite_names[rock_idx % len(rock_sprite_names)]
            rock_sprite = self.asset_manager.get_sprite(rock_sprite_name)
            rock_idx += 1
            
            if rock_sprite:
                # Scale to obstacle size
                original_width = rock_sprite.get_width()
                original_height = rock_sprite.get_height()
                size_w = int(radius * 3.0)
                size_h = int(radius * 3.0)
                scaled_sprite = self.asset_manager.get_scaled_sprite(rock_sprite_name, size_w, size_h)
                if scaled_sprite:
                    # Draw rock sprite (centered) - clean sprite
                    sprite_rect = scaled_sprite.get_rect(center=(int(pos[0]), int(pos[1])))
                    self.screen.blit(scaled_sprite, sprite_rect)
            else:
                # Fallback: Simple brown circle
                pygame.draw.circle(self.screen, self.colors["obstacle"], (int(pos[0]), int(pos[1])), int(radius))
    
    def _draw_pollution_zones(self, pollution_zones: List[Dict[str, Any]]) -> None:
        """Draw pollution zones - simple dark purple circles, no complex effects."""
        for zone in pollution_zones:
            center = zone["center"]
            radius = zone["radius"]
            
            # Pollution zone - Darker, more visible
            pollution_surface = pygame.Surface((int(radius*2), int(radius*2)), pygame.SRCALPHA)
            
            # Draw strong gradient circle
            # Outer dark ring
            pygame.draw.circle(pollution_surface, (20, 0, 40, 100), (int(radius), int(radius)), int(radius))
            # Inner dark core
            for r in range(int(radius), 0, -5):
                alpha = int(180 * (1.0 - r / radius)) # More opaque at center
                color = (30, 10, 50, alpha)
                pygame.draw.circle(pollution_surface, color, (int(radius), int(radius)), r)
                
            # Add a faint toxic green border
            pygame.draw.circle(pollution_surface, (50, 100, 50, 100), (int(radius), int(radius)), int(radius), 2)
            
            self.screen.blit(pollution_surface, (int(center[0] - radius), int(center[1] - radius)))
    
    def _draw_current_field(self, current_field: Any) -> None:
        """Draw current field visualization."""
        if not hasattr(current_field, 'get_current_field'):
            return
        
        try:
            X, Y, U, V = current_field.get_current_field(
                self.width, self.height, self.current_grid_size
            )
            
            for i in range(self.current_grid_size):
                for j in range(self.current_grid_size):
                    x, y = X[i, j], Y[i, j]
                    u, v = U[i, j], V[i, j]
                    
                    # Scale current vector for visualization
                    scale = 20
                    end_x = x + u * scale
                    end_y = y + v * scale
                    
                    # Draw current vector
                    pygame.draw.line(
                        self.screen,
                        self.colors["current"],
                        (int(x), int(y)),
                        (int(end_x), int(end_y)),
                        1
                    )
                    
                    # Draw arrow head
                    if np.linalg.norm([u, v]) > 0.01:
                        angle = math.atan2(v, u)
                        arrow_length = 5
                        arrow_angle = math.pi / 6
                        
                        arrow_x1 = end_x - arrow_length * math.cos(angle - arrow_angle)
                        arrow_y1 = end_y - arrow_length * math.sin(angle - arrow_angle)
                        arrow_x2 = end_x - arrow_length * math.cos(angle + arrow_angle)
                        arrow_y2 = end_y - arrow_length * math.sin(angle + arrow_angle)
                        
                        pygame.draw.line(
                            self.screen,
                            self.colors["current"],
                            (int(end_x), int(end_y)),
                            (int(arrow_x1), int(arrow_y1)),
                            1
                        )
                        pygame.draw.line(
                            self.screen,
                            self.colors["current"],
                            (int(end_x), int(end_y)),
                            (int(arrow_x2), int(arrow_y2)),
                            1
                        )
        except Exception:
            pass
    
    def _draw_hud(self, agent_energy: float, info: Optional[Dict[str, Any]]) -> None:
        """Draw clean, readable HUD with premium styling."""
        # HUD background panel - positioned top left
        hud_width = 240
        hud_height = 170
        hud_x = 20
        hud_y = 20
        
        # 1. Background Panel (Semi-transparent dark blue/black)
        hud_surface = pygame.Surface((hud_width, hud_height), pygame.SRCALPHA)
        # Dark panel with rounded corners
        pygame.draw.rect(hud_surface, (10, 30, 60, 220), (0, 0, hud_width, hud_height), border_radius=12)
        # Subtle cyan border
        pygame.draw.rect(hud_surface, (100, 200, 255, 120), (0, 0, hud_width, hud_height), width=1, border_radius=12)
        self.screen.blit(hud_surface, (hud_x, hud_y))
        
        content_x = hud_x + 15
        current_y = hud_y + 15
        
        # 2. Energy Bar (Top of HUD)
        bar_width = hud_width - 30
        bar_height = 14
        
        # Label above bar
        energy_label = self.small_font.render(f"ENERGY {int(agent_energy)}%", True, (200, 240, 255))
        self.screen.blit(energy_label, (content_x, current_y))
        current_y += 18
        
        # Bar Background
        pygame.draw.rect(self.screen, (20, 40, 60), (content_x, current_y, bar_width, bar_height), border_radius=7)
        
        # Bar Fill
        if agent_energy > 0:
            fill_width = int(bar_width * (max(0, agent_energy) / 100.0))
            if fill_width > 0:
                # Dynamic color
                if agent_energy > 50:
                    color = (100, 255, 150) # Greenish cyan
                elif agent_energy > 20:
                    color = (255, 200, 50)  # Yellow
                else:
                    color = (255, 60, 60)   # Red
                
                pygame.draw.rect(self.screen, color, (content_x, current_y, fill_width, bar_height), border_radius=7)
                # Gloss
                pygame.draw.rect(self.screen, (255, 255, 255, 50), (content_x, current_y, fill_width, bar_height//2), border_radius=7)
        
        current_y += bar_height + 20
        
        # 3. Stats Matrix
        col1_x = content_x
        col2_x = content_x + 110
        row_h = 35
        
        # Start looking nicer than lines
        self._draw_stat_item(col1_x, current_y, "STEP", str(self.current_step))
        self._draw_stat_item(col2_x, current_y, "REWARD", f"{self.current_reward:.1f}")
        current_y += row_h
        
        self._draw_stat_item(col1_x, current_y, "TOTAL", f"{self.episode_reward:.0f}")
        
        dist = 0
        if info and "distance_to_goal" in info:
            dist = int(info['distance_to_goal'])
        self._draw_stat_item(col2_x, current_y, "GOAL", f"{dist}m")
        
        current_y += row_h + 10
        
        # Goal Reached
        if info and "goal_reached" in info and info["goal_reached"]:
             msg = self.font.render("TARGET REACHED!", True, (100, 255, 100))
             msg_rect = msg.get_rect(center=(hud_x + hud_width//2, current_y))
             self.screen.blit(msg, msg_rect)
             
        # Keyboard hints (bottom right)
        if self.render_mode == "human":
            self._draw_keyboard_hints()

    def _draw_stat_item(self, x: int, y: int, label: str, value: str) -> None:
        """Helper to draw a stat item."""
        lbl = self.small_font.render(label, True, (120, 160, 200))
        self.screen.blit(lbl, (x, y))
        val = self.font.render(value, True, (255, 255, 255))
        self.screen.blit(val, (x, y + 14))
        
    def _draw_keyboard_hints(self) -> None:
        """Draw unobtrusive keyboard hints."""
        hint_x = self.width - 130
        hint_y = self.height - 90
        hints = [
            ("C: Currents", self.show_currents_layer),
            ("P: Predators", self.show_predators_layer),
            ("B: Bubbles", self.show_bubbles_layer),
            ("K: Caustics", self.show_caustics_layer)
        ]
        for i, (hint, enabled) in enumerate(hints):
            color = (200, 255, 200) if enabled else (100, 100, 100)
            hint_text = self.small_font.render(hint, True, color)
            self.screen.blit(hint_text, (hint_x, hint_y + i * 18))
    
    def _generate_caustic_overlay(self) -> None:
        """Generate caustic light overlay pattern (pre-built) - only in upper water."""
        self.caustic_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        
        random.seed(42)  # Deterministic
        
        # Only generate caustics in upper 60% of screen (water area, not seabed)
        water_area_height = int(self.height * 0.6)
        
        for _ in range(8):  # Fewer caustics
            x = random.randint(0, self.width)
            y = random.randint(0, water_area_height)  # Only in upper water
            size = random.randint(30, 80)  # Smaller caustics
            
            # Very subtle elliptical light pattern
            light_surface = pygame.Surface((size*2, size*2), pygame.SRCALPHA)
            for i in range(size, 0, -10):
                alpha = int(8 * (1.0 - i / size))  # Much lower alpha
                color = (255, 255, 220, alpha)
                pygame.draw.ellipse(light_surface, color, (size-i, size-i, i*2, i*2), 1)
            
            self.caustic_surface.blit(light_surface, (x - size, y - size))
    
    def _draw_caustic_overlay(self) -> None:
        """Draw caustic light overlay - very subtle, only in water area."""
        if self.caustic_surface is None:
            return
        
        # Reuse surface, just shift it
        animated_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        
        # Subtle movement
        offset_x = int(8 * math.sin(self.animation_time * 0.2))
        offset_y = int(3 * math.cos(self.animation_time * 0.15))
        
        animated_surface.blit(self.caustic_surface, (offset_x, offset_y))
        animated_surface.set_alpha(10)  # Very subtle
        
        self.screen.blit(animated_surface, (0, 0))
    
    def _get_rgb_array(self) -> np.ndarray:
        """Get RGB array from pygame surface."""
        surface_string = pygame.surfarray.array3d(self.screen)
        rgb_array = np.transpose(surface_string, (1, 0, 2))
        return rgb_array
    
    def close(self) -> None:
        """Close the renderer."""
        if self.render_mode == "human":
            pygame.display.quit()
        pygame.quit()
    
    def reset_trail(self) -> None:
        """Reset the agent trail."""
        self.agent_trail = []
    
    def reset_episode(self) -> None:
        """Reset episode state (trail, rewards, step counter)."""
        self.agent_trail = []
        self.current_step = 0
        self.current_reward = 0.0
        self.episode_reward = 0.0
    
    def _handle_keyboard_input(self) -> None:
        """Handle keyboard input for layer toggles."""
        keys = pygame.key.get_pressed()
        
        # Toggle currents (C)
        if keys[pygame.K_c]:
            if not hasattr(self, '_c_pressed'):
                self.show_currents_layer = not self.show_currents_layer
                self._c_pressed = True
        else:
            self._c_pressed = False
        
        # Toggle predators (P)
        if keys[pygame.K_p]:
            if not hasattr(self, '_p_pressed'):
                self.show_predators_layer = not self.show_predators_layer
                self._p_pressed = True
        else:
            self._p_pressed = False
        
        # Toggle bubbles (B)
        if keys[pygame.K_b]:
            if not hasattr(self, '_b_pressed'):
                self.show_bubbles_layer = not self.show_bubbles_layer
                self._b_pressed = True
        else:
            self._b_pressed = False
        
        # Toggle caustics (K)
        if keys[pygame.K_k]:
            if not hasattr(self, '_k_pressed'):
                self.show_caustics_layer = not self.show_caustics_layer
                self._k_pressed = True
        else:
            self._k_pressed = False
