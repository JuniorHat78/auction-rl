import random


def seed_all(seed: int, deterministic_torch: bool = False) -> None:
    random.seed(seed)

    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None

    if np is not None:
        np.random.seed(seed)

    try:
        import torch
    except ImportError:  # pragma: no cover
        torch = None

    if torch is not None:
        torch.manual_seed(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True)
