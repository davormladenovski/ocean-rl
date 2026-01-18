"""
Asset manager for loading and managing sprites in the OceanRL environment.
"""

import os
import pygame
from typing import Dict, List, Optional, Tuple
from pathlib import Path


class AssetManager:
    """
    Manages loading and caching of game assets (sprites, textures, etc.).
    """
    
    def __init__(self, assets_dir: str = "assets"):
        """
        Initialize the asset manager.
        
        Args:
            assets_dir: Directory containing asset files
        """
        self.assets_dir = Path(assets_dir)
        self.sprites: Dict[str, pygame.Surface] = {}
        self.scaled_sprites: Dict[Tuple[str, int, int], pygame.Surface] = {}
        self._assets_loaded = False
        
        # Don't load assets immediately - wait for pygame to be properly initialized
    
    def _ensure_assets_loaded(self) -> None:
        """Ensure assets are loaded, loading them if necessary."""
        if not self._assets_loaded:
            self._load_assets()
            self._assets_loaded = True
    
    def _load_assets(self) -> None:
        """Load all available assets."""
        if not self.assets_dir.exists():
            print(f"Warning: Assets directory {self.assets_dir} not found")
            return
        
        # Initialize pygame if not already done
        if not pygame.get_init():
            pygame.init()
        
        # Set a dummy video mode if not set (required for image loading)
        if pygame.display.get_surface() is None:
            pygame.display.set_mode((1, 1), pygame.HIDDEN)
        
        # Load all PNG files
        for png_file in self.assets_dir.glob("*.png"):
            try:
                sprite = pygame.image.load(str(png_file))
                # Convert to optimize for faster blitting
                sprite = sprite.convert_alpha()
                self.sprites[png_file.stem] = sprite
            except pygame.error as e:
                # Silently skip errors - assets might not be critical
                pass
    
    def get_sprite(self, name: str) -> Optional[pygame.Surface]:
        """
        Get a sprite by name.
        
        Args:
            name: Sprite name (without extension)
            
        Returns:
            Pygame surface or None if not found
        """
        self._ensure_assets_loaded()
        return self.sprites.get(name)
    
    def get_scaled_sprite(self, name: str, width: int, height: int) -> Optional[pygame.Surface]:
        """
        Get a scaled sprite by name.
        
        Args:
            name: Sprite name (without extension)
            width: Target width
            height: Target height
            
        Returns:
            Scaled pygame surface or None if not found
        """
        self._ensure_assets_loaded()
        cache_key = (name, width, height)
        if cache_key in self.scaled_sprites:
            return self.scaled_sprites[cache_key]
        
        sprite = self.get_sprite(name)
        if sprite is not None:
            scaled_sprite = pygame.transform.scale(sprite, (width, height))
            self.scaled_sprites[cache_key] = scaled_sprite
            return scaled_sprite
        
        return None
    
    def get_fish_sprites(self) -> Dict[str, pygame.Surface]:
        """Get all fish sprites."""
        self._ensure_assets_loaded()
        fish_sprites = {}
        for name, sprite in self.sprites.items():
            if name.startswith("fish_") and not name.endswith("_outline") and not name.endswith("_skeleton"):
                fish_sprites[name] = sprite
        return fish_sprites
    
    def get_seaweed_sprites(self) -> Dict[str, pygame.Surface]:
        """Get all seaweed sprites."""
        self._ensure_assets_loaded()
        seaweed_sprites = {}
        for name, sprite in self.sprites.items():
            if name.startswith("seaweed_") and not name.endswith("_outline"):
                seaweed_sprites[name] = sprite
        return seaweed_sprites
    
    def get_rock_sprites(self) -> Dict[str, pygame.Surface]:
        """Get all rock sprites."""
        self._ensure_assets_loaded()
        rock_sprites = {}
        for name, sprite in self.sprites.items():
            if name.startswith("rock_") and not name.endswith("_outline"):
                rock_sprites[name] = sprite
        return rock_sprites
    
    def get_terrain_sprites(self) -> Dict[str, pygame.Surface]:
        """Get all terrain sprites."""
        self._ensure_assets_loaded()
        terrain_sprites = {}
        for name, sprite in self.sprites.items():
            if name.startswith("terrain_") and not name.endswith("_outline"):
                terrain_sprites[name] = sprite
        return terrain_sprites
    
    def get_bubble_sprites(self) -> Dict[str, pygame.Surface]:
        """Get all bubble sprites."""
        self._ensure_assets_loaded()
        bubble_sprites = {}
        for name, sprite in self.sprites.items():
            if name.startswith("bubble_"):
                bubble_sprites[name] = sprite
        return bubble_sprites
    
    def get_hud_sprites(self) -> Dict[str, pygame.Surface]:
        """Get all HUD sprites."""
        self._ensure_assets_loaded()
        hud_sprites = {}
        for name, sprite in self.sprites.items():
            if name.startswith("hud_"):
                hud_sprites[name] = sprite
        return hud_sprites
    
    def get_background_sprites(self) -> Dict[str, pygame.Surface]:
        """Get all background sprites."""
        self._ensure_assets_loaded()
        bg_sprites = {}
        for name, sprite in self.sprites.items():
            if name.startswith("background_"):
                bg_sprites[name] = sprite
        return bg_sprites
    
    def get_number_sprite(self, digit: int) -> Optional[pygame.Surface]:
        """
        Get HUD number sprite for a digit.
        
        Args:
            digit: Digit (0-9)
            
        Returns:
            Number sprite or None if not found
        """
        return self.get_sprite(f"hud_number_{digit}")
    
    def get_available_assets(self) -> List[str]:
        """Get list of all available asset names."""
        self._ensure_assets_loaded()
        return list(self.sprites.keys())
    
    def get_asset_count(self) -> int:
        """Get total number of loaded assets."""
        self._ensure_assets_loaded()
        return len(self.sprites)


class EnvironmentDecorator:
    """
    Manages decorative elements in the ocean environment.
    """
    
    def __init__(self, asset_manager: AssetManager, world_width: int, world_height: int):
        """
        Initialize the environment decorator.
        
        Args:
            asset_manager: Asset manager instance
            world_width: World width
            world_height: World height
        """
        self.asset_manager = asset_manager
        self.world_width = world_width
        self.world_height = world_height
        
        # Decorative elements
        self.seaweed_positions: List[Tuple[float, float, str]] = []  # (x, y, sprite_name)
        self.rock_positions: List[Tuple[float, float, str]] = []     # (x, y, sprite_name)
        self.bubble_positions: List[Tuple[float, float, str, float]] = []  # (x, y, sprite_name, time)
        
        # Generate decorative elements
        self._generate_decorations()
    
    def _generate_decorations(self) -> None:
        """Generate decorative elements for the environment."""
        import random
        random.seed(42)  # For reproducible decorations
        
        # Ensure assets are loaded before generating decorations
        self.asset_manager._ensure_assets_loaded()
        
        # Get available sprites
        seaweed_sprites = list(self.asset_manager.get_seaweed_sprites().keys())
        rock_sprites = list(self.asset_manager.get_rock_sprites().keys())
        bubble_sprites = list(self.asset_manager.get_bubble_sprites().keys())
        
        # Generate seaweed
        if seaweed_sprites:
            for _ in range(15):
                x = random.uniform(50, self.world_width - 50)
                y = random.uniform(50, self.world_height - 50)
                sprite_name = random.choice(seaweed_sprites)
                self.seaweed_positions.append((x, y, sprite_name))
        
        # Generate rocks
        if rock_sprites:
            for _ in range(8):
                x = random.uniform(30, self.world_width - 30)
                y = random.uniform(30, self.world_height - 30)
                sprite_name = random.choice(rock_sprites)
                self.rock_positions.append((x, y, sprite_name))
        
        # Generate bubbles (will be animated)
        if bubble_sprites:
            for _ in range(20):
                x = random.uniform(0, self.world_width)
                y = random.uniform(0, self.world_height)
                sprite_name = random.choice(bubble_sprites)
                time_offset = random.uniform(0, 10)
                self.bubble_positions.append((x, y, sprite_name, time_offset))
    
    def update_bubbles(self, dt: float) -> None:
        """
        Update bubble animations.
        
        Args:
            dt: Time delta
        """
        import math
        import random
        
        for i, (x, y, sprite_name, time_offset) in enumerate(self.bubble_positions):
            # Animate bubbles floating upward with slight horizontal drift
            new_y = y - dt * 20  # Float upward
            new_x = x + math.sin(time_offset + dt * 0.5) * 5  # Slight horizontal drift
            
            # Reset bubble position if it goes off screen
            if new_y < -50:
                new_y = self.world_height + 50
                new_x = random.uniform(0, self.world_width)
            
            self.bubble_positions[i] = (new_x, new_y, sprite_name, time_offset)
    
    def get_decorations(self) -> Tuple[List[Tuple[float, float, str]], List[Tuple[float, float, str]], List[Tuple[float, float, str, float]]]:
        """
        Get all decorative elements.
        
        Returns:
            Tuple of (seaweed_positions, rock_positions, bubble_positions)
        """
        return self.seaweed_positions, self.rock_positions, self.bubble_positions
