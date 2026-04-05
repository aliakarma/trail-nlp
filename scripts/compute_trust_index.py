"""Compute Trust Index from saved prediction JSONL files.

Designed to be run after ``scripts/predict.py`` produces predictions for
the source-language, parallel English, and noisy variants of a test set.

Usage::

    python scripts/compute_trust_index.py \\
        --src-preds  outputs/predictions/saraiki_test_preds.jsonl \\
        --tgt-preds  outputs/predictions/english_test_preds.jsonl \\
        --noisy-preds outputs/predictions/noisy_test_preds.jsonl \\
        --output     outputs/results/trust_index_report.json

    # With custom weights
    python scripts/compute_trust_index.py \\
        --src-preds outputs/predictions/saraiki_test_preds.jsonl \\
        --weights 0.5 0.25 0.25
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from trail.metrics.trust_index import TrustIndex
from trail.utils.io import save_json
from trail.utils.logging import get_logger

logger = get_logger(__name__)


def load_predictions(path: Path) -> dict[str, Any]:
    """Load a prediction JSONL file and extract arrays.

    Args:
        path: Path to a JSONL prediction file produced by
              ``scripts/predict.py``.

    Returns:
        Dictionary with keys ``predictions``, ``confidences``,
        ``gold_labels``, ``correctness``.
    """
    predictions: list[int] = []
    confidences: list[float] = []
    gold_labels: list[int] = []
    correct: list[float] = []

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec: dict[str, Any] = json.loads(line)
            predictions.append(int(rec.get("prediction", -1)))
            confidences.append(float(rec.get("confidence", 0.0)))
            if "gold_label" in rec:
                gold_labels.append(int(rec["gold_label"]))
                correct.append(float(rec.get("correct", False)))

    return {
        "predictions": predictions,
        "confidences": np.array(confidences, dtype=np.float64),
        "gold_labels": gold_labels,
        "correctness": np.array(correct, dtype=np.float64),
    }


def compute_trust_index(
    src_preds_path: Path,
    tgt_preds_path: Optional[Path] = None,
    noisy_preds_path: Optional[Path] = None,
    weights: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3),
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute Trust Index from saved prediction files.

    Args:
        src_preds_path:   Path to source-language prediction JSONL.
        tgt_preds_path:   Path to parallel English prediction JSONL.
                          If ``None``, consistency is set to 0.0.
        noisy_preds_path: Path to noisy-variant prediction JSONL.
                          If ``None``, robustness is set to 0.0.
        weights:          Trust Index weight tuple ``(w_ece, w_cons, w_rob)``.
        n_bins:           Number of ECE bins. Default 15.

    Returns:
        Full Trust Index report dictionary.
    """
    src = load_predictions(src_preds_path)
    logger.info("Source predictions: %d examples", len(src["predictions"]))

    # ECE from source predictions
    from trail.metrics.ece import ExpectedCalibrationError
    ece_metric = ExpectedCalibrationError(n_bins=n_bins)
    ece_result = ece_metric(src["confidences"], src["correctness"])
    logger.info("ECE = %.4f", ece_result.ece)

    # Cross-lingual consistency
    consistency = 0.0
    if tgt_preds_path is not None:
        tgt = load_predictions(tgt_preds_path)
        n = min(len(src["predictions"]), len(tgt["predictions"]))
        consistency = float(
            sum(
                s == t
                for s, t in zip(src["predictions"][:n], tgt["predictions"][:n])
            )
        ) / max(n, 1)
        logger.info("Consistency = %.4f  (n=%d pairs)", consistency, n)
    else:
        logger.warning("--tgt-preds not provided; Consistency set to 0.0.")

    # Noise robustness
    robustness = 0.0
    if noisy_preds_path is not None:
        noisy = load_predictions(noisy_preds_path)
        n = min(len(src["predictions"]), len(noisy["predictions"]))
        robustness = float(
            sum(
                c == ns
                for c, ns in zip(src["predictions"][:n], noisy["predictions"][:n])
            )
        ) / max(n, 1)
        logger.info("Robustness = %.4f  (n=%d pairs)", robustness, n)
    else:
        logger.warning("--noisy-preds not provided; Robustness set to 0.0.")

    # Trust Index
    ti = TrustIndex(weights=weights, n_bins=n_bins)
    ti_score = ti(ece=ece_result.ece, consistency=consistency, robustness=robustness)
    logger.info("Trust Index = %.4f  (w=%.2f/%.2f/%.2f)", ti_score, *weights)

    # Accuracy (macro)
    if src["gold_labels"]:
        accuracy = float(np.mean(src["correctness"])) * 100.0
    else:
        accuracy = float("nan")

    return {
        "n_examples": len(src["predictions"]),
        "accuracy": round(accuracy, 2),
        "ece": round(ece_result.ece, 4),
        "consistency": round(consistency, 4),
        "robustness": round(robustness, 4),
        "trust_index": round(ti_score, 4),
        "weights": list(weights),
        "n_bins": n_bins,
        "per_bin": {
            "accuracies": ece_result.bin_accs.tolist(),
            "confidences": ece_result.bin_confs.tolist(),
            "counts": ece_result.bin_counts.tolist(),
        },
    }


def main() -> None:
    """CLI entry point for the compute_trust_index script."""
    parser = argparse.ArgumentParser(
        description="Compute Trust Index from saved TRAIL prediction files."
    )
    parser.add_argument(
        "--src-preds", type=Path, required=True,
        help="Source-language prediction JSONL (from scripts/predict.py).",
    )
    parser.add_argument(
        "--tgt-preds", type=Path, default=None,
        help="Parallel English prediction JSONL (for consistency metric).",
    )
    parser.add_argument(
        "--noisy-preds", type=Path, default=None,
        help="Noisy-variant prediction JSONL (for robustness metric).",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/results/trust_index_report.json"),
        help="Output JSON path. Default: outputs/results/trust_index_report.json",
    )
    parser.add_argument(
        "--weights", type=float, nargs=3, default=[1 / 3, 1 / 3, 1 / 3],
        metavar=("W_ECE", "W_CONS", "W_ROB"),
        help="Trust Index weights (must sum to 1.0). Default: equal weights.",
    )
    parser.add_argument(
        "--n-bins", type=int, default=15,
        help="Number of ECE bins. Default: 15.",
    )

    args = parser.parse_args()

    weights_tuple: tuple[float, float, float] = (
        args.weights[0], args.weights[1], args.weights[2]
    )
    if abs(sum(weights_tuple) - 1.0) > 1e-6:
        parser.error(
            f"Weights must sum to 1.0; got {args.weights} (sum={sum(args.weights):.6f})."
        )

    report = compute_trust_index(
        src_preds_path=args.src_preds,
        tgt_preds_path=args.tgt_preds,
        noisy_preds_path=args.noisy_preds,
        weights=weights_tuple,
        n_bins=args.n_bins,
    )

    save_json(report, args.output)
    print(json.dumps({k: v for k, v in report.items() if k != "per_bin"}, indent=2))


if __name__ == "__main__":
    main()
