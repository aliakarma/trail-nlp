"""TRAIL training entry point.

Usage::

    # Train TRAIL (XLM-R) on Saraiki — single seed
    python scripts/train.py --config-name trail_xlmr_saraiki seed=42

    # Override specific hyperparameters
    python scripts/train.py --config-name trail_xlmr_saraiki \
        loss.lambda_calib=2.0 training.learning_rate=1e-5 seed=42

    # Multirun sweep
    python scripts/train.py --config-name trail_xlmr_saraiki \
        --multirun seed=42,43,44,45,46
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import hydra
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from transformers import get_cosine_schedule_with_warmup

from trail.data.registry import build_dataloader, build_tokenizer
from trail.inference.trust_gated import TrustGatedPredictor
from trail.losses.registry import build_loss
from trail.metrics.trust_index import TrustIndex
from trail.models.registry import build_model
from trail.training.callbacks import BestModelCheckpoint, EarlyStopping
from trail.training.trainer import TrailTrainer
from trail.utils.io import build_results_record, save_checkpoint, save_json
from trail.utils.logging import get_logger
from trail.utils.seed import set_seed

logger = get_logger(__name__)


# ── Scheduler factory ─────────────────────────────────────────────────────


def build_scheduler(
    optimizer: AdamW,
    num_training_steps: int,
    warmup_ratio: float = 0.1,
    scheduler_type: str = "cosine",
) -> Any:
    """Build a learning-rate scheduler with linear warm-up.

    Args:
        optimizer:           Configured AdamW optimiser.
        num_training_steps:  Total number of optimiser steps across all epochs.
        warmup_ratio:        Fraction of steps used for linear warm-up.
        scheduler_type:      ``'cosine'`` or ``'linear'``.

    Returns:
        A HuggingFace ``LambdaLR``-based scheduler.
    """
    num_warmup_steps = int(warmup_ratio * num_training_steps)
    return get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )


# ── Main ──────────────────────────────────────────────────────────────────


@hydra.main(config_path="../configs", config_name="trail_xlmr_saraiki", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Full TRAIL training pipeline.

    Args:
        cfg: Hydra config composed from ``configs/`` YAML files.
    """
    # ── Reproducibility ───────────────────────────────────────────────────
    set_seed(cfg.seed)

    # ── Logging setup ─────────────────────────────────────────────────────
    run_name = f"{cfg.model.name}_{cfg.experiment_name}_seed{cfg.seed}"
    logger.info("Starting run: %s", run_name)
    logger.info("Config:\n%s", OmegaConf.to_yaml(cfg))

    use_wandb = cfg.logging.get("wandb_project") is not None
    if use_wandb:
        wandb.init(
            project=cfg.logging.wandb_project,
            entity=cfg.logging.get("wandb_entity"),
            name=run_name,
            config=OmegaConf.to_container(cfg, resolve=True),
            tags=[cfg.model.name, cfg.data.language, cfg.experiment_name],
        )

    # ── Device ────────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    # ── Components ────────────────────────────────────────────────────────
    tokenizer = build_tokenizer(cfg)
    train_loader = build_dataloader(cfg, tokenizer, split="train")
    dev_loader = build_dataloader(cfg, tokenizer, split="dev", shuffle=False)

    cfg.model.task = cfg.data.task
    model = build_model(cfg.model)
    loss_fn = build_loss(cfg.loss)

    num_training_steps = (
        len(train_loader) // cfg.training.grad_accum_steps
    ) * cfg.training.epochs

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        eps=1e-8,
    )
    scheduler = build_scheduler(
        optimizer,
        num_training_steps=num_training_steps,
        warmup_ratio=cfg.training.warmup_ratio,
        scheduler_type=cfg.training.lr_scheduler,
    )

    trainer = TrailTrainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        grad_accum=cfg.training.grad_accum_steps,
        max_grad_norm=cfg.training.max_grad_norm,
        use_fp16=cfg.training.get("fp16", False),
        use_bf16=cfg.training.get("bf16", False),
        log_every_n=cfg.logging.log_every_n_steps,
    )

    save_dir = Path(cfg.logging.save_dir) / run_name
    checkpoint_cb = BestModelCheckpoint(
        save_dir=save_dir,
        monitor="trust_index",
        save_top_k=cfg.logging.save_top_k,
    )
    early_stop_cb = EarlyStopping(patience=3, monitor="trust_index")

    ti_metric = TrustIndex(
        weights=tuple(cfg.evaluation.ti_weights),  # type: ignore[arg-type]
        n_bins=cfg.evaluation.ece_bins,
    )

    # ── Training loop ─────────────────────────────────────────────────────
    best_val_metrics: dict[str, float] = {}
    t_start = time.time()

    for epoch in range(cfg.training.epochs):
        logger.info("═" * 60)
        logger.info("Epoch %d / %d", epoch + 1, cfg.training.epochs)

        # Train
        train_metrics = trainer.train_epoch(train_loader)
        logger.info("Train | %s", _fmt_metrics(train_metrics))

        # Validate
        val_output = trainer.validate(dev_loader, return_predictions=True)
        
        tgt_preds = val_output.get("tgt_predictions")
        noisy_preds = val_output.get("noisy_predictions")
        
        tgt_preds_list = tgt_preds.tolist() if tgt_preds is not None else val_output["predictions"].tolist()
        noisy_preds_list = noisy_preds.tolist() if noisy_preds is not None else val_output["predictions"].tolist()
        
        ti_result = ti_metric.from_predictions(
            confidences=val_output["confidences"],
            correctness=val_output["correctness"],
            src_preds=val_output["predictions"].tolist(),
            tgt_preds=tgt_preds_list,
            clean_preds=val_output["predictions"].tolist(),
            noisy_preds=noisy_preds_list,
            task_type="generation" if cfg.data.task == "mt" else "classification"
        )

        accuracy = float((val_output["predictions"] == val_output["labels"]).mean()) * 100.0
        val_metrics: dict[str, float] = {
            "val_loss": val_output["val_loss"],
            "accuracy": accuracy,
            "ece": ti_result.ece,
            "consistency": ti_result.consistency,
            "robustness": ti_result.robustness,
            "trust_index": ti_result.trust_index,
        }
        logger.info("Val   | %s", _fmt_metrics(val_metrics))

        # Calibrate trust-gating threshold
        predictor = TrustGatedPredictor(model=model, device=device)
        tau = predictor.calibrate_threshold(
            val_output["confidences"],
            val_output["labels"],
            min_coverage=cfg.inference.min_coverage,
        )

        # W&B logging
        if use_wandb:
            wandb.log(
                {**train_metrics, **val_metrics, "epoch": epoch + 1, "tau": tau},
                step=epoch,
            )

        # Checkpoint
        is_best = checkpoint_cb.step(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            metrics=val_metrics,
            extra={"trust_threshold": tau},
        )
        if is_best:
            best_val_metrics = val_metrics.copy()
            best_val_metrics["trust_threshold"] = tau

        # Early stopping
        if early_stop_cb.step(val_metrics):
            logger.info("Early stopping triggered at epoch %d.", epoch + 1)
            break

    train_hours = (time.time() - t_start) / 3600.0
    logger.info("Training complete in %.2f hours.", train_hours)

    # ── Final evaluation on test set ──────────────────────────────────────
    test_loader = build_dataloader(cfg, tokenizer, split="test", shuffle=False)
    test_output = trainer.validate(test_loader, return_predictions=True)
    test_ti = ti_metric.from_predictions(
        confidences=test_output["confidences"],
        correctness=test_output["correctness"],
        src_preds=test_output["predictions"].tolist(),
        tgt_preds=test_output["predictions"].tolist(),
        clean_preds=test_output["predictions"].tolist(),
        noisy_preds=test_output["predictions"].tolist(),
    )
    test_accuracy = float(
        (test_output["predictions"] == test_output["labels"]).mean()
    ) * 100.0

    test_predictor = TrustGatedPredictor(
        model=model,
        threshold=best_val_metrics.get("trust_threshold"),
        device=device,
    )
    test_acc_gated, test_coverage = test_predictor.selective_accuracy(
        confidences=test_output["confidences"],
        labels=test_output["labels"],
        predictions=test_output["predictions"],
    )

    # ── Persist results ───────────────────────────────────────────────────
    results = build_results_record(
        run_name=run_name,
        model=cfg.model.name,
        loss_variant=_infer_variant(cfg.loss),
        language=cfg.data.language,
        seed=cfg.seed,
        metrics={
            "accuracy": test_accuracy,
            "ece": test_ti.ece,
            "consistency": test_ti.consistency,
            "robustness": test_ti.robustness,
            "trust_index": test_ti.trust_index,
        },
        per_task_metrics={},
        trust_gated={
            "threshold": best_val_metrics.get("trust_threshold"),
            "coverage": test_coverage,
            "selective_accuracy": test_acc_gated * 100.0,
        },
        training_info={
            "total_epochs": cfg.training.epochs,
            "best_val_ti": best_val_metrics.get("trust_index"),
            "train_time_hours": round(train_hours, 2),
            "hardware": f"{torch.cuda.device_count()}x GPU",
        },
    )

    results_path = Path(cfg.logging.results_dir) / f"{run_name}.json"
    save_json(results, results_path)
    logger.info("Results saved → %s", results_path)

    if use_wandb:
        wandb.log({"test/" + k: v for k, v in results["metrics"].items()})
        wandb.finish()

    logger.info("Run '%s' complete. Trust Index: %.3f", run_name, test_ti.trust_index)


# ── Helpers ───────────────────────────────────────────────────────────────


def _fmt_metrics(m: dict[str, float]) -> str:
    """Format a metrics dict as a compact string for logging."""
    return "  ".join(f"{k.split('/')[-1]}={v:.4f}" for k, v in m.items())


def _infer_variant(loss_cfg: DictConfig) -> str:
    """Infer the experiment variant label from loss weights."""
    la = float(loss_cfg.get("lambda_align", 0.0))
    lc = float(loss_cfg.get("lambda_calib", 0.0))
    le = float(loss_cfg.get("lambda_ent", 0.0))
    if la == 0.0 and lc == 0.0 and le == 0.0:
        return "noalign"
    if la > 0.0 and lc == 0.0 and le == 0.0:
        return "alignonly"
    return "trail"


if __name__ == "__main__":
    main()  # type: ignore[call-arg]
