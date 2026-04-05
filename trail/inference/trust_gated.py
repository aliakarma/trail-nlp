"""Trust-Gated Inference: abstention rule based on predicted confidence.

Implements Equation (5) of the paper:

    Output(x) = ŷ_θ(x)   if p̂_θ(x) ≥ τ
                [ABSTAIN] otherwise
"""

from __future__ import annotations

from typing import ClassVar, Optional

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from trail.utils.logging import get_logger

logger = get_logger(__name__)

# Sentinel value returned for abstained predictions
ABSTAIN_LABEL: int = -1


class TrustGatedPredictor:
    """Wraps a trained TRAIL model with confidence-based abstention.

    The threshold ``τ`` can be:

    - Provided directly via the ``threshold`` argument.
    - Automatically calibrated from a validation set by calling
      :meth:`calibrate_threshold`, which selects the smallest ``τ`` such
      that empirical coverage ≥ ``min_coverage``.

    Args:
        model: A trained TRAIL model (any ``nn.Module`` that produces logits
            from ``(input_ids, attention_mask)``).
        threshold: Initial confidence threshold ``τ`` in ``(0, 1)``.
            If ``None``, :meth:`calibrate_threshold` must be called before
            :meth:`predict`.
        device: Torch device string. Defaults to ``'cuda'`` if available.

    Attributes:
        ABSTAIN: Class variable holding the abstention sentinel value (-1).

    Example::
        predictor = TrustGatedPredictor(model=trained_model)
        predictor.calibrate_threshold(val_confs, val_labels, min_coverage=0.80)
        preds, confs, abstain_mask = predictor.predict(input_ids, attention_mask)
        print(f"Coverage: {(~abstain_mask).float().mean():.2%}")
    """

    ABSTAIN: ClassVar[int] = ABSTAIN_LABEL

    def __init__(
        self,
        model: nn.Module,
        threshold: Optional[float] = None,
        device: Optional[str] = None,
    ) -> None:
        self.model = model
        self.threshold: Optional[float] = threshold

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str,
        model_class: type[nn.Module],
        device: Optional[str] = None,
        **model_kwargs: object,
    ) -> "TrustGatedPredictor":
        """Load a predictor from a saved checkpoint.

        Args:
            checkpoint_path: Path to a ``.pt`` checkpoint or HuggingFace
                model ID.
            model_class: The ``nn.Module`` subclass to instantiate.
            device: Device string. Auto-detected if ``None``.
            **model_kwargs: Additional keyword arguments forwarded to
                ``model_class.__init__``.

        Returns:
            A :class:`TrustGatedPredictor` with the loaded model and
            the threshold stored in the checkpoint (if any).
        """
        from trail.utils.io import load_checkpoint

        ckpt = load_checkpoint(checkpoint_path)
        model = model_class(**model_kwargs)
        model.load_state_dict(ckpt["model_state_dict"])
        threshold = ckpt.get("trust_threshold", None)
        logger.info(
            "Loaded checkpoint from '%s' (threshold=%s).", checkpoint_path, threshold
        )
        return cls(model=model, threshold=threshold, device=device)

    @torch.no_grad()
    def predict(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run trust-gated inference on a batch of inputs.

        Args:
            input_ids:      ``(N, L)`` token ID tensor.
            attention_mask: ``(N, L)`` binary attention mask tensor.

        Returns:
            A 3-tuple ``(predictions, confidences, abstain_mask)``:

            - ``predictions``:  ``(N,)`` int tensor; predicted labels for
              confident examples, :attr:`ABSTAIN` (-1) elsewhere.
            - ``confidences``:  ``(N,)`` float tensor of max softmax
              probabilities.
            - ``abstain_mask``: ``(N,)`` bool tensor; ``True`` where the
              model abstained (confidence < τ).

        Raises:
            RuntimeError: If ``threshold`` has not been set.
        """
        if self.threshold is None:
            raise RuntimeError(
                "Threshold τ has not been set. Call calibrate_threshold() first "
                "or pass threshold= to the constructor."
            )

        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)

        logits: Tensor = self.model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=-1)
        confidences, argmax_preds = probs.max(dim=-1)

        abstain_mask = confidences < self.threshold
        predictions = argmax_preds.clone()
        predictions[abstain_mask] = self.ABSTAIN

        return predictions, confidences, abstain_mask

    def calibrate_threshold(
        self,
        val_confidences: np.ndarray,
        val_labels: np.ndarray,
        min_coverage: float = 0.80,
    ) -> float:
        """Select the threshold τ that achieves at least ``min_coverage``.

        Sweeps τ from high to low and returns the largest value at which
        coverage ≥ ``min_coverage``.

        Args:
            val_confidences: ``(N,)`` predicted confidences on the validation
                set.
            val_labels:      ``(N,)`` ground-truth labels (not used directly
                but kept for API symmetry; use for selective-accuracy logging).
            min_coverage:    Minimum required coverage fraction. Default 0.80.

        Returns:
            The selected threshold ``τ``, which is also stored as
            ``self.threshold``.

        Raises:
            ValueError: If ``min_coverage`` is not in ``(0, 1]``.
        """
        if not (0.0 < min_coverage <= 1.0):
            raise ValueError(
                f"min_coverage must be in (0, 1], got {min_coverage}."
            )

        val_confidences = np.asarray(val_confidences, dtype=np.float64)
        n = len(val_confidences)

        # Sweep τ from high to low; take smallest τ with coverage ≥ min_coverage
        candidate_thresholds = np.sort(np.unique(val_confidences))[::-1]
        selected_tau = 0.0

        for tau in candidate_thresholds:
            coverage = float((val_confidences >= tau).sum()) / n
            if coverage >= min_coverage:
                selected_tau = float(tau)
                break

        self.threshold = selected_tau
        actual_coverage = float((val_confidences >= selected_tau).sum()) / n
        logger.info(
            "Threshold calibrated: τ=%.4f → coverage=%.2f%% (target=%.0f%%).",
            selected_tau,
            actual_coverage * 100,
            min_coverage * 100,
        )
        return selected_tau

    def coverage_accuracy_curve(
        self,
        confidences: np.ndarray,
        labels: np.ndarray,
        predictions: np.ndarray,
        n_points: int = 50,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute the coverage–accuracy curve by sweeping τ.

        At each threshold value the selective accuracy is computed on the
        subset of examples with confidence ≥ τ. This produces Figure 3
        of the paper.

        Args:
            confidences:  ``(N,)`` predicted confidence values.
            labels:       ``(N,)`` ground-truth labels.
            predictions:  ``(N,)`` model predictions (before trust gating).
            n_points:     Number of equally spaced τ values to evaluate.

        Returns:
            A 2-tuple ``(coverages, accuracies)``, each a ``(n_points,)``
            float array. Both are sorted by descending τ (ascending coverage).
        """
        confidences = np.asarray(confidences, dtype=np.float64)
        labels = np.asarray(labels)
        predictions = np.asarray(predictions)
        n = len(confidences)

        thresholds = np.linspace(0.0, 1.0, n_points)
        coverages = np.zeros(n_points, dtype=np.float64)
        accuracies = np.zeros(n_points, dtype=np.float64)

        for i, tau in enumerate(thresholds):
            mask = confidences >= tau
            coverages[i] = float(mask.sum()) / n
            if mask.sum() > 0:
                accuracies[i] = float((predictions[mask] == labels[mask]).mean())

        # Sort by ascending coverage (descending τ)
        order = np.argsort(coverages)
        return coverages[order], accuracies[order]

    def selective_accuracy(
        self,
        confidences: np.ndarray,
        labels: np.ndarray,
        predictions: np.ndarray,
        tau: Optional[float] = None,
    ) -> tuple[float, float]:
        """Compute selective accuracy and coverage at a given threshold.

        Args:
            confidences:  ``(N,)`` predicted confidence values.
            labels:       ``(N,)`` ground-truth labels.
            predictions:  ``(N,)`` model predictions.
            tau:          Threshold to use. Defaults to ``self.threshold``.

        Returns:
            2-tuple ``(selective_accuracy, coverage)``.

        Raises:
            RuntimeError: If ``tau`` is None and ``self.threshold`` is None.
        """
        tau = tau if tau is not None else self.threshold
        if tau is None:
            raise RuntimeError("No threshold set. Call calibrate_threshold() first.")

        confidences = np.asarray(confidences, dtype=np.float64)
        labels = np.asarray(labels)
        predictions = np.asarray(predictions)

        mask = confidences >= tau
        coverage = float(mask.sum()) / len(confidences)

        if mask.sum() == 0:
            return 0.0, coverage

        acc = float((predictions[mask] == labels[mask]).mean())
        return acc, coverage
