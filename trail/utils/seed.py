"""Reproducibility utilities: global seed management."""

from __future__ import annotations

import os
import random

import numpy as np
import torch

from trail.utils.logging import get_logger

logger = get_logger(__name__)


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Fix all random seeds for reproducibility.

    Sets seeds for Python :mod:`random`, :mod:`numpy`, and PyTorch (CPU
    and all CUDA devices). Optionally enables cuDNN deterministic mode.

    Args:
        seed: Integer seed value. Paper experiments use seeds 42–46.
        deterministic: If ``True``, sets ``torch.backends.cudnn.deterministic``
            and ``torch.backends.cudnn.benchmark`` to enforce determinism.
            This may reduce GPU throughput slightly.

    Example::
        set_seed(42)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True  # type: ignore[attr-defined]
        torch.backends.cudnn.benchmark = False  # type: ignore[attr-defined]
        os.environ["PYTHONHASHSEED"] = str(seed)

    logger.debug("Global seed set to %d (deterministic=%s).", seed, deterministic)
