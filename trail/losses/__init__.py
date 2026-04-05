"""Loss functions: TRAIL composite loss and its four components."""

from __future__ import annotations

from trail.losses.alignment import AlignmentLoss
from trail.losses.entropy_reg import EntropyRegulariser
from trail.losses.mmce import MMCELoss
from trail.losses.registry import build_loss
from trail.losses.trail_loss import TrailLoss, TrailLossOutput

__all__: list[str] = [
    "TrailLoss",
    "TrailLossOutput",
    "MMCELoss",
    "AlignmentLoss",
    "EntropyRegulariser",
    "build_loss",
]
