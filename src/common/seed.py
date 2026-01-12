"""Seed helpers for reproducibility."""

import random


def set_seed(seed: int) -> None:
    """Set Python random seed. Extend with numpy/torch as needed."""
    random.seed(seed)

    # Optional: uncomment when numpy/torch are installed.
    # import numpy as np
    # import torch
    # np.random.seed(seed)
    # torch.manual_seed(seed)
    # if torch.cuda.is_available():
    #     torch.cuda.manual_seed_all(seed)
