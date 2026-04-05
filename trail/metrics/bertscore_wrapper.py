"""Thin wrapper around the ``bert_score`` library for MT evaluation."""

from __future__ import annotations

from typing import Optional

import numpy as np

from trail.utils.logging import get_logger

logger = get_logger(__name__)

# Model used for BERTScore in the paper (Section 5.4)
DEFAULT_BERTSCORE_MODEL: str = "microsoft/deberta-xlarge-mnli"


def compute_bertscore(
    predictions: list[str],
    references: list[str],
    model_type: str = DEFAULT_BERTSCORE_MODEL,
    lang: str = "en",
    device: Optional[str] = None,
    batch_size: int = 32,
    verbose: bool = False,
) -> dict[str, float]:
    """Compute BERTScore precision, recall, and F1.

    Args:
        predictions: List of generated strings (hypotheses).
        references:  List of reference strings. Must match length of
            ``predictions``.
        model_type:  HuggingFace model ID for BERTScore computation.
        lang:        Language hint for the scoring model.
        device:      Device string, e.g. ``'cuda'`` or ``'cpu'``.
            If ``None``, auto-detected.
        batch_size:  Scoring batch size.
        verbose:     If ``True``, show a tqdm progress bar.

    Returns:
        Dictionary with keys ``bertscore_p``, ``bertscore_r``,
        ``bertscore_f1`` (all macro-averaged floats).

    Raises:
        ImportError: If ``bert-score`` is not installed.
        ValueError:  If ``predictions`` and ``references`` differ in length.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions and references must have the same length; "
            f"got {len(predictions)} vs {len(references)}."
        )

    try:
        from bert_score import score as _bert_score
    except ImportError as exc:
        raise ImportError(
            "bert-score is required for MT evaluation. "
            "Install with: pip install bert-score>=0.3.13"
        ) from exc

    logger.info(
        "Computing BERTScore on %d examples with model '%s'.",
        len(predictions),
        model_type,
    )

    precision, recall, f1 = _bert_score(
        predictions,
        references,
        model_type=model_type,
        lang=lang,
        device=device,
        batch_size=batch_size,
        verbose=verbose,
    )

    p_arr: np.ndarray = precision.numpy()
    r_arr: np.ndarray = recall.numpy()
    f1_arr: np.ndarray = f1.numpy()

    return {
        "bertscore_p": float(p_arr.mean()),
        "bertscore_r": float(r_arr.mean()),
        "bertscore_f1": float(f1_arr.mean()),
    }
