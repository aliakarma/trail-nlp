"""Trust Index (TI): composite reliability metric (Section 4.4 of the paper).

Aggregates ECE, cross-lingual consistency, and noise robustness into a
single scalar in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np

from trail.metrics.consistency import CrossLingualConsistency
from trail.metrics.ece import ECEResult, ExpectedCalibrationError
from trail.metrics.robustness import NoiseRobustness

# Default equal weights (maximum-entropy choice under no domain prior)
_DEFAULT_WEIGHTS: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)


@dataclass
class TrustIndexResult:
    """Full output of :meth:`TrustIndex.from_predictions`.

    Attributes:
        trust_index:  Scalar TI value in ``[0, 1]``.
        ece:          Scalar ECE value.
        consistency:  Cross-lingual consistency score.
        robustness:   Noise robustness score.
        ece_result:   Full :class:`ECEResult` with per-bin statistics.
    """

    trust_index: float
    ece: float
    consistency: float
    robustness: float
    ece_result: ECEResult

    def as_dict(self) -> dict[str, float]:
        """Return a flat ``{name: float}`` mapping for logging or JSON output.

        Returns:
            Dictionary with keys ``trust_index``, ``ece``, ``consistency``,
            ``robustness``.
        """
        return {
            "trust_index": self.trust_index,
            "ece": self.ece,
            "consistency": self.consistency,
            "robustness": self.robustness,
        }


class TrustIndex:
    """Composite Trust Index aggregating ECE, consistency, and robustness.

    .. math::

        \\text{TI}(f_\\theta) = w_1 (1 - \\text{ECE})
            + w_2 \\cdot \\text{Consistency}
            + w_3 \\cdot \\text{Robustness}

    All three components lie in :math:`[0, 1]`; ECE is inverted so that
    higher is always better. The Trust Index itself lies in :math:`[0, 1]`.

    Default weights :math:`w_1 = w_2 = w_3 = 1/3` are the maximum-entropy
    choice under the absence of domain-specific prioritisation.

    Args:
        weights: Tuple ``(w1, w2, w3)`` summing to 1.0.
            - ``w1``: weight on ``(1 - ECE)``
            - ``w2``: weight on Consistency
            - ``w3``: weight on Robustness
        n_bins:  Number of bins for internal ECE computation.

    Raises:
        ValueError: If weights do not sum to 1.0 (within tolerance 1e-6).

    Example::
        ti = TrustIndex()
        score = ti(ece=0.06, consistency=0.90, robustness=0.88)
        print(f"Trust Index: {score:.3f}")   # → 0.907

        # Or compute all components at once from raw predictions:
        result = ti.from_predictions(
            confidences, correctness,
            src_preds, tgt_preds,
            clean_preds, noisy_preds,
        )
        print(result.as_dict())
    """

    def __init__(
        self,
        weights: tuple[float, float, float] = _DEFAULT_WEIGHTS,
        n_bins: int = 15,
    ) -> None:
        w1, w2, w3 = weights
        if abs(w1 + w2 + w3 - 1.0) > 1e-6:
            raise ValueError(
                f"Weights must sum to 1.0; got w1={w1}, w2={w2}, w3={w3} "
                f"(sum={w1 + w2 + w3:.8f})."
            )
        for i, w in enumerate((w1, w2, w3), start=1):
            if w < 0.0:
                raise ValueError(f"All weights must be non-negative; w{i}={w}.")

        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.n_bins = n_bins
        self._ece_metric = ExpectedCalibrationError(n_bins=n_bins)
        self._consistency_metric = CrossLingualConsistency()
        self._robustness_metric = NoiseRobustness()

    def __call__(
        self,
        ece: float,
        consistency: float,
        robustness: float,
    ) -> float:
        """Compute the Trust Index from pre-computed component scores.

        Args:
            ece:         Expected Calibration Error in ``[0, 1]``.
            consistency: Cross-lingual consistency in ``[0, 1]``.
            robustness:  Noise robustness in ``[0, 1]``.

        Returns:
            Scalar Trust Index in ``[0, 1]``.

        Raises:
            ValueError: If any component is outside ``[0, 1]``.
        """
        for name, val in (("ece", ece), ("consistency", consistency), ("robustness", robustness)):
            if not (0.0 <= val <= 1.0):
                raise ValueError(
                    f"'{name}' must be in [0, 1], got {val}."
                )

        return self.w1 * (1.0 - ece) + self.w2 * consistency + self.w3 * robustness

    def from_predictions(
        self,
        confidences: np.ndarray,
        correctness: np.ndarray,
        src_preds: list[Any],
        tgt_preds: list[Any],
        clean_preds: list[Any],
        noisy_preds: list[Any],
        task_type: Literal["classification", "generation"] = "classification",
    ) -> TrustIndexResult:
        """Compute all three components and the Trust Index from raw predictions.

        Args:
            confidences:  ``(N,)`` max predicted probabilities in ``[0, 1]``.
            correctness:  ``(N,)`` binary correctness indicators (1 = correct).
            src_preds:    Predictions on source-language (e.g. Saraiki) inputs.
            tgt_preds:    Predictions on parallel English inputs.
            clean_preds:  Predictions on clean inputs.
            noisy_preds:  Predictions on noise-augmented inputs.
            task_type:    ``'classification'`` or ``'generation'``.

        Returns:
            :class:`TrustIndexResult` with all components and the scalar TI.
        """
        ece_result = self._ece_metric(confidences, correctness)
        consistency = self._consistency_metric(src_preds, tgt_preds, task_type)
        robustness = self._robustness_metric(clean_preds, noisy_preds)
        ti = self(ece=ece_result.ece, consistency=consistency, robustness=robustness)

        return TrustIndexResult(
            trust_index=ti,
            ece=ece_result.ece,
            consistency=consistency,
            robustness=robustness,
            ece_result=ece_result,
        )

    @property
    def weights(self) -> tuple[float, float, float]:
        """Return the weight tuple ``(w1, w2, w3)``."""
        return (self.w1, self.w2, self.w3)
