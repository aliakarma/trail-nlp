"""Cross-lingual prediction consistency metric.

Measures the fraction of parallel example pairs where the model makes the
same prediction in both languages (Definition 4.2 of the paper).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

# BERTScore similarity threshold for generative task consistency
DEFAULT_BERTSCORE_THRESHOLD: float = 0.9


class CrossLingualConsistency:
    """Cross-lingual prediction consistency.

    .. math::

        \\text{Consistency}(f_\\theta) = \\frac{1}{N'} \\sum_{i=1}^{N'}
        \\mathbf{1}\\!\\left[\\hat{y}_\\theta(x_i^{\\text{sr}})
        = \\hat{y}_\\theta(x_i^{\\text{en}})\\right]

    For classification tasks, consistency is computed via exact label match.
    For generative tasks (MT), consistency uses BERTScore cosine similarity
    thresholded at ``bert_threshold``.

    Args:
        bert_threshold: Minimum BERTScore F1 for two outputs to count as
            consistent. Default 0.9 (as used in the paper).

    Example::
        metric = CrossLingualConsistency()
        score = metric(src_preds, tgt_preds, task_type="classification")
        print(f"Consistency: {score:.4f}")
    """

    def __init__(self, bert_threshold: float = DEFAULT_BERTSCORE_THRESHOLD) -> None:
        if not (0.0 <= bert_threshold <= 1.0):
            raise ValueError(
                f"bert_threshold must be in [0, 1], got {bert_threshold}."
            )
        self.bert_threshold = bert_threshold

    def __call__(
        self,
        src_predictions: list[Any],
        tgt_predictions: list[Any],
        task_type: Literal["classification", "generation"] = "classification",
    ) -> float:
        """Compute cross-lingual consistency.

        Args:
            src_predictions: Predictions on source-language inputs.
                For classification: list of integer labels.
                For generation: list of string outputs.
            tgt_predictions: Predictions on the corresponding parallel
                English inputs. Must have the same length as ``src_predictions``.
            task_type: ``'classification'`` (exact match) or
                ``'generation'`` (BERTScore similarity).

        Returns:
            Consistency score in ``[0, 1]``. Higher is better.

        Raises:
            ValueError: If lists have different lengths.
        """
        if len(src_predictions) != len(tgt_predictions):
            raise ValueError(
                f"src_predictions and tgt_predictions must have the same length; "
                f"got {len(src_predictions)} vs {len(tgt_predictions)}."
            )
        if len(src_predictions) == 0:
            return 0.0

        if task_type == "classification":
            return self._classification_consistency(src_predictions, tgt_predictions)
        if task_type == "generation":
            return self._generation_consistency(src_predictions, tgt_predictions)
        raise ValueError(
            f"task_type must be 'classification' or 'generation', got '{task_type}'."
        )

    def _classification_consistency(
        self,
        src_preds: list[Any],
        tgt_preds: list[Any],
    ) -> float:
        """Exact label match consistency.

        Args:
            src_preds: Source-language label predictions.
            tgt_preds: Target-language label predictions.

        Returns:
            Fraction of pairs where predictions agree.
        """
        matches = sum(s == t for s, t in zip(src_preds, tgt_preds))
        return matches / len(src_preds)

    def _generation_consistency(
        self,
        src_preds: list[str],
        tgt_preds: list[str],
    ) -> float:
        """BERTScore-based consistency for generative task outputs.

        Args:
            src_preds: Generated strings from source-language inputs.
            tgt_preds: Generated strings from target-language inputs.

        Returns:
            Fraction of pairs with BERTScore F1 >= ``bert_threshold``.
        """
        try:
            from bert_score import score as bert_score_fn
        except ImportError as e:
            raise ImportError(
                "bert-score is required for generation consistency. "
                "Install with: pip install bert-score"
            ) from e

        # Compute BERTScore between source and target outputs
        _p, _r, f1 = bert_score_fn(
            src_preds,
            tgt_preds,
            lang="en",      # use English model as a proxy for cross-lingual scoring
            verbose=False,
        )
        f1_np: np.ndarray = f1.numpy()
        return float((f1_np >= self.bert_threshold).mean())
