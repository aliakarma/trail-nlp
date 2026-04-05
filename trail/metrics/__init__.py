"""Evaluation metrics: ECE, consistency, robustness, Trust Index, BERTScore."""

from __future__ import annotations

from trail.metrics.bertscore_wrapper import compute_bertscore
from trail.metrics.consistency import CrossLingualConsistency
from trail.metrics.ece import ECEResult, ExpectedCalibrationError
from trail.metrics.robustness import NoiseRobustness
from trail.metrics.trust_index import TrustIndex, TrustIndexResult

__all__: list[str] = [
    "ExpectedCalibrationError",
    "ECEResult",
    "CrossLingualConsistency",
    "NoiseRobustness",
    "TrustIndex",
    "TrustIndexResult",
    "compute_bertscore",
]
