"""TRAIL single-file inference script.

Loads a trained checkpoint and runs trust-gated inference on a JSONL
input file, writing predictions and confidence scores to an output file.

Usage::

    python scripts/predict.py \\
        --checkpoint outputs/checkpoints/trail_xlmr_saraiki_seed42/best_model.pt \\
        --input data/saraiki_trust_bench/sentiment/test.jsonl \\
        --output outputs/predictions/sentiment_test_preds.jsonl \\
        --model xlmr \\
        --task sentiment \\
        --threshold 0.73
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import torch
from transformers import AutoTokenizer

from trail.inference.trust_gated import ABSTAIN_LABEL, TrustGatedPredictor
from trail.models.registry import build_model
from trail.utils.io import load_checkpoint, save_json
from trail.utils.logging import get_logger
from trail.utils.seed import set_seed

logger = get_logger(__name__)


def predict_file(
    checkpoint_path: Path,
    input_path: Path,
    output_path: Path,
    model_name: str = "xlmr",
    pretrained_checkpoint: str = "FacebookAI/xlm-roberta-base",
    task: str = "sentiment",
    threshold: Optional[float] = None,
    min_coverage: float = 0.80,
    batch_size: int = 32,
    max_seq_length: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    """Run TRAIL inference on a JSONL file and write predictions.

    Args:
        checkpoint_path:      Path to the trained ``.pt`` checkpoint.
        input_path:           Path to the input JSONL file.
        output_path:          Path to write prediction JSONL output.
        model_name:           Model architecture key: ``'xlmr'`` or
                              ``'llama_lora'``.
        pretrained_checkpoint: HuggingFace model ID for the tokeniser.
        task:                 Task type: ``'sentiment'``, ``'qa'``,
                              or ``'mt'``.
        threshold:            Trust-gating threshold τ. If ``None``,
                              loaded from the checkpoint or left uncalibrated.
        min_coverage:         Minimum coverage for automatic threshold
                              selection if ``threshold`` is ``None`` and
                              no checkpoint threshold is available.
        batch_size:           Inference batch size.
        max_seq_length:       Maximum token sequence length.
        seed:                 Random seed for reproducibility.

    Returns:
        Summary dictionary with coverage and prediction statistics.
    """
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s | Checkpoint: %s", device, checkpoint_path)

    # ── Load model ────────────────────────────────────────────────────────
    from omegaconf import OmegaConf

    model_cfg = OmegaConf.create({
        "name": model_name,
        "pretrained_checkpoint": pretrained_checkpoint,
        "num_labels": 2,
        "alignment_layer": -1,
        "pooling": "cls",
        "classifier_dropout": 0.1,
        "task": task,
    })
    model = build_model(model_cfg)

    ckpt = load_checkpoint(checkpoint_path)
    model.load_state_dict(ckpt["model_state_dict"])
    ckpt_threshold: Optional[float] = ckpt.get("trust_threshold")
    effective_threshold = threshold or ckpt_threshold

    predictor = TrustGatedPredictor(
        model=model,
        threshold=effective_threshold,
        device=device,
    )

    # ── Load tokeniser ────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(pretrained_checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Load input records ────────────────────────────────────────────────
    records: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    logger.info("Loaded %d input records from %s", len(records), input_path)

    if predictor.threshold is None:
        logger.warning(
            "No threshold available. Defaulting to 0.5 (set --threshold for "
            "proper trust-gating)."
        )
        predictor.threshold = 0.5

    # ── Batched inference ─────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_preds: list[int] = []
    all_confs: list[float] = []
    all_abstained: list[bool] = []

    for batch_start in range(0, len(records), batch_size):
        batch_records = records[batch_start: batch_start + batch_size]

        texts = [r.get("text", r.get("sentence", "")) for r in batch_records]
        enc = tokenizer(
            texts,
            max_length=max_seq_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        preds, confs, abstain = predictor.predict(input_ids, attention_mask)

        all_preds.extend(preds.cpu().tolist())
        all_confs.extend(confs.cpu().tolist())
        all_abstained.extend(abstain.cpu().tolist())

    # ── Write output ──────────────────────────────────────────────────────
    with output_path.open("w", encoding="utf-8") as fh:
        for record, pred, conf, abstained in zip(
            records, all_preds, all_confs, all_abstained
        ):
            out: dict[str, Any] = {
                "id": record.get("id", ""),
                "prediction": pred if not abstained else ABSTAIN_LABEL,
                "confidence": round(conf, 6),
                "abstained": bool(abstained),
            }
            if "label" in record:
                out["gold_label"] = record["label"]
                out["correct"] = (pred == record["label"]) and not abstained
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")

    n_abstained = sum(all_abstained)
    coverage = (len(records) - n_abstained) / max(len(records), 1)
    n_correct = sum(
        1 for r, p, a in zip(records, all_preds, all_abstained)
        if not a and "label" in r and p == r["label"]
    )
    n_answered = len(records) - n_abstained
    sel_acc = n_correct / max(n_answered, 1)

    summary: dict[str, Any] = {
        "n_examples": len(records),
        "n_abstained": n_abstained,
        "coverage": round(coverage, 4),
        "selective_accuracy": round(sel_acc, 4),
        "threshold": predictor.threshold,
        "output": str(output_path),
    }
    logger.info(
        "Inference complete | coverage=%.2f%% | sel_acc=%.2f%%",
        coverage * 100, sel_acc * 100,
    )
    return summary


def main() -> None:
    """CLI entry point for the predict script."""
    parser = argparse.ArgumentParser(
        description="TRAIL trust-gated inference on a JSONL input file."
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True,
        help="Path to a trained .pt checkpoint file.",
    )
    parser.add_argument(
        "--input", type=Path, required=True,
        help="Input JSONL file.",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Output JSONL file for predictions.",
    )
    parser.add_argument(
        "--model", type=str, default="xlmr",
        choices=["xlmr", "llama_lora"],
        help="Model architecture. Default: xlmr.",
    )
    parser.add_argument(
        "--pretrained-checkpoint", type=str,
        default="FacebookAI/xlm-roberta-base",
        help="HuggingFace checkpoint ID for the tokeniser.",
    )
    parser.add_argument(
        "--task", type=str, default="sentiment",
        choices=["sentiment", "qa", "mt"],
        help="Task type. Default: sentiment.",
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="Trust-gating threshold τ. Default: loaded from checkpoint.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Inference batch size. Default: 32.",
    )
    parser.add_argument(
        "--max-seq-length", type=int, default=256,
        help="Maximum token sequence length. Default: 256.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed. Default: 42.",
    )

    args = parser.parse_args()

    summary = predict_file(
        checkpoint_path=args.checkpoint,
        input_path=args.input,
        output_path=args.output,
        model_name=args.model,
        pretrained_checkpoint=args.pretrained_checkpoint,
        task=args.task,
        threshold=args.threshold,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
