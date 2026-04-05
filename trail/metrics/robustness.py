"""Noise robustness metric (Definition 4.3 of the paper).

Measures prediction stability under character-level noise perturbations.
"""

from __future__ import annotations

from typing import Any


class NoiseRobustness:
    """Fraction of examples where the model makes the same prediction on
    the clean input and its noise-augmented variant.

    .. math::

        \\text{Robustness}(f_\\theta) = \\frac{1}{N} \\sum_{i=1}^{N}
        \\mathbf{1}\\!\\left[\\hat{y}_\\theta(x_i) = \\hat{y}_\\theta(\\tilde{x}_i)\\right]

    Args:
        None

    Example::
        metric = NoiseRobustness()
        score = metric(clean_preds, noisy_preds)
        print(f"Robustness: {score:.4f}")
    """

    def __call__(
        self,
        clean_predictions: list[Any],
        noisy_predictions: list[Any],
    ) -> float:
        """Compute noise robustness.

        Args:
            clean_predictions: Predictions on clean (unperturbed) inputs.
                For classification: list of integer labels.
                For generation: list of strings.
            noisy_predictions: Predictions on the corresponding
                noise-augmented variants. Must have the same length.

        Returns:
            Robustness score in ``[0, 1]``. Higher is better.

        Raises:
            ValueError: If lists have different lengths.
        """
        if len(clean_predictions) != len(noisy_predictions):
            raise ValueError(
                f"clean_predictions and noisy_predictions must have the same length; "
                f"got {len(clean_predictions)} vs {len(noisy_predictions)}."
            )
        if len(clean_predictions) == 0:
            return 0.0

        matches = sum(c == n for c, n in zip(clean_predictions, noisy_predictions))
        return matches / len(clean_predictions)
