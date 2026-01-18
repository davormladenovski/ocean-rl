"""
OceanRL: A custom Gymnasium environment for ocean-based reinforcement learning.

This package provides a complete framework for training and evaluating
deep reinforcement learning algorithms in a simulated underwater environment.
"""

__version__ = "0.1.0"
__author__ = "OceanRL Team"

from .envs.ocean_env import OceanEnv

__all__ = ["OceanEnv"]
