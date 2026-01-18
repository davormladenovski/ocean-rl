"""
Seeding utilities for reproducible experiments.
"""

import random
import numpy as np
import torch
from typing import Optional


def set_seed(seed: Optional[int] = None) -> None:
    """
    Set random seeds for reproducible experiments.
    
    Args:
        seed: Random seed. If None, no seeding is performed.
    """
    if seed is not None:
        # Python random
        random.seed(seed)
        
        # NumPy
        np.random.seed(seed)
        
        # PyTorch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        
        # Make PyTorch deterministic
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        print(f"Random seed set to {seed}")


def get_random_seed() -> int:
    """
    Generate a random seed.
    
    Returns:
        Random integer seed
    """
    return random.randint(0, 2**32 - 1)
