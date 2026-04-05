"""
TRAIL: Trust-Aware Cross-Lingual Alignment for Reliable LLMs.

Paper  : https://arxiv.org/abs/2501.00001
GitHub : https://github.com/trail-nlp/trail-nlp
"""

from __future__ import annotations

__version__ = "1.0.0"

from trail.inference.trust_gated import TrustGatedPredictor
from trail.losses.trail_loss import TrailLoss
from trail.metrics.trust_index import TrustIndex

__all__: list[str] = [
    "TrailLoss",
    "TrustIndex",
    "TrustGatedPredictor",
    "__version__",
]
