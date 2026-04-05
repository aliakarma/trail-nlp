"""Inference utilities: trust-gated prediction with abstention."""

from __future__ import annotations

from trail.inference.trust_gated import ABSTAIN_LABEL, TrustGatedPredictor

__all__: list[str] = ["TrustGatedPredictor", "ABSTAIN_LABEL"]
