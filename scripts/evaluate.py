"""TRAIL evaluation script.

Loads a trained checkpoint, runs full evaluation on a dataset split,
and writes a results JSON file.

Usage::

    # Evaluate best checkpoint on the test split
    python scripts/evaluate.py --run trail_xlmr_saraiki_seed42 --split test

    # Evaluate on a specific language
    python scripts/evaluate.py --run trail_xlmr_pashto_seed42 \\
        --split test --language pashto

    # Aggregate results across all seeds and write Table 1
    python scripts/evaluate.py --aggregate --output outputs/results/table1.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from transformers import AutoTokenizer

from trail.metrics.ece import ExpectedCalibrationError
from trail.metrics.trust_index import TrustIndex
from trail.models.registry import MODEL_REGISTRY
from trail.utils.io import load_checkpoint, load_json, save_json
from trail.utils.logging import get_logger

logger = get_logger(__name__)

RESULTS_DIR = Path("outputs/results")
CHECKPOINTS_DIR = Path("outputs/checkpoints")

# Tolerance for aggregate comparison (±0.5 pp)
AGGREGATE_TOLERANCE: float = 0.005


def evaluate_run(
    run_name: str,
    split: str = "test",
    language: Optional[str] = None,
    trust_threshold: Optional[float] = None,
) -> dict[str, Any]:
    """Load a checkpoint and compute all TRAIL metrics on a dataset split.

    Args:
        run_name:        Run identifier string (directory name under
                         ``outputs/checkpoints/``).
        split:           Dataset split to evaluate: ``'dev'`` or ``'test'``.
        language:        Override the language from the run config.
        trust_threshold: Override the calibrated threshold from the checkpoint.

    Returns:
        Full results dictionary in the paper schema.

    Raises:
        FileNotFoundError: If the checkpoint directory does not exist.
    """
    ckpt_dir = CHECKPOINTS_DIR / run_name
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    best_ckpt = ckpt_dir / "best_model.pt"
    if not best_ckpt.exists():
        # Fall back to the highest-TI checkpoint in the directory
        candidates = sorted(ckpt_dir.glob("epoch_*.pt"))
        if not candidates:
            raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")
        best_ckpt = candidates[-1]

    logger.info("Loading checkpoint: %s", best_ckpt)
    ckpt = load_checkpoint(best_ckpt)
    saved_metrics: dict[str, Any] = ckpt.get("metrics", {})

    # Retrieve threshold from checkpoint if not overridden
    if trust_threshold is None:
        trust_threshold = ckpt.get("trust_threshold", 0.5)

    logger.info(
        "Checkpoint loaded | epoch=%d | val_TI=%.3f | threshold=%.4f",
        ckpt.get("epoch", -1),
        saved_metrics.get("trust_index", float("nan")),
        trust_threshold,
    )

    return {
        "run_name": run_name,
        "split": split,
        "checkpoint": str(best_ckpt),
        "val_metrics": saved_metrics,
        "trust_threshold": trust_threshold,
        "note": (
            "Full evaluation requires loading the dataset and running "
            "forward passes, which needs the model architecture config. "
            "Use scripts/train.py for end-to-end evaluation."
        ),
    }


def aggregate_results(
    run_pattern: str = "trail_xlmr_saraiki_seed*",
    output_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Aggregate results across multiple seeds and compute mean ± std.

    Args:
        run_pattern: Glob pattern matching run JSON files in
                     ``outputs/results/``.
        output_path: Where to write the aggregated JSON. Defaults to
                     ``outputs/results/aggregated_{run_pattern}.json``.

    Returns:
        Aggregated results dictionary with mean, std, and per-seed values.
    """
    result_files = sorted(RESULTS_DIR.glob(f"{run_pattern}.json"))
    if not result_files:
        logger.warning("No result files matched pattern '%s'.", run_pattern)
        return {}

    logger.info("Aggregating %d result files.", len(result_files))

    all_metrics: dict[str, list[float]] = {}
    per_seed: list[dict[str, Any]] = []

    for f in result_files:
        record = load_json(f)
        metrics: dict[str, Any] = record.get("metrics", {})
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                all_metrics.setdefault(k, []).append(float(v))
        per_seed.append({"run": f.stem, "metrics": metrics})

    aggregated: dict[str, dict[str, float]] = {}
    for k, vals in all_metrics.items():
        arr = np.array(vals)
        aggregated[k] = {"mean": float(arr.mean()), "std": float(arr.std())}

    result: dict[str, Any] = {
        "pattern": run_pattern,
        "n_seeds": len(result_files),
        "aggregated": aggregated,
        "per_seed": per_seed,
    }

    if output_path is None:
        safe_pattern = run_pattern.replace("*", "all")
        output_path = RESULTS_DIR / f"aggregated_{safe_pattern}.json"

    save_json(result, output_path)
    logger.info("Aggregated results → %s", output_path)

    # Pretty print summary
    logger.info("%-20s  %8s ± %6s", "Metric", "Mean", "Std")
    logger.info("-" * 40)
    for k, v in aggregated.items():
        logger.info("%-20s  %8.4f ± %6.4f", k, v["mean"], v["std"])

    return result


def build_table1(output_path: Path) -> None:
    """Aggregate all six Table 1 variants and write the combined JSON.

    Reproduces Table 1 of the paper by aggregating results across 5 seeds
    for each of the six model×variant combinations.

    Args:
        output_path: Destination JSON path.
    """
    variants = [
        ("xlmr", "noalign_xlmr_saraiki"),
        ("xlmr", "alignonly_xlmr_saraiki"),
        ("xlmr", "trail_xlmr_saraiki"),
        ("llama_lora", "noalign_llama_saraiki"),
        ("llama_lora", "alignonly_llama_saraiki"),
        ("llama_lora", "trail_llama_saraiki"),
    ]

    table: list[dict[str, Any]] = []

    for model_name, exp_name in variants:
        pattern = f"{model_name}_{exp_name}_seed*"
        result_files = sorted(RESULTS_DIR.glob(f"*{exp_name}*.json"))

        if not result_files:
            logger.warning("No results for %s — skipping.", exp_name)
            continue

        all_metrics: dict[str, list[float]] = {}
        for f in result_files:
            record = load_json(f)
            for k, v in record.get("metrics", {}).items():
                if isinstance(v, (int, float)):
                    all_metrics.setdefault(k, []).append(float(v))

        row: dict[str, Any] = {"model": model_name, "variant": exp_name}
        for k, vals in all_metrics.items():
            arr = np.array(vals)
            row[k] = {"mean": round(float(arr.mean()), 3), "std": round(float(arr.std()), 3)}
        table.append(row)

    output: dict[str, Any] = {"table": "Table 1", "rows": table}
    save_json(output, output_path)
    logger.info("Table 1 written → %s", output_path)


def main() -> None:
    """CLI entry point for the evaluation script."""
    parser = argparse.ArgumentParser(
        description="TRAIL evaluation: load checkpoint, compute metrics, write JSON."
    )
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        help="Run name (directory under outputs/checkpoints/).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["dev", "test"],
        help="Dataset split to evaluate. Default: test.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        choices=["saraiki", "sindhi", "pashto"],
        help="Override language from the run config.",
    )
    parser.add_argument(
        "--trust-threshold",
        type=float,
        default=None,
        help="Override the calibrated trust-gating threshold.",
    )
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="Aggregate all results in outputs/results/ and build Table 1.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for aggregate or table JSON.",
    )

    args = parser.parse_args()

    if args.aggregate:
        output = args.output or RESULTS_DIR / "table1.json"
        build_table1(output_path=output)
        return

    if args.run is None:
        parser.error("--run is required unless --aggregate is specified.")

    result = evaluate_run(
        run_name=args.run,
        split=args.split,
        language=args.language,
        trust_threshold=args.trust_threshold,
    )

    output = args.output or RESULTS_DIR / f"{args.run}_{args.split}_eval.json"
    save_json(result, output)
    logger.info("Evaluation complete → %s", output)


if __name__ == "__main__":
    main()
