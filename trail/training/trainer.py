"""TRAIL training loop: one epoch of forward + backward + logging."""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.cuda.amp import GradScaler
from torch.amp import autocast
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from trail.losses.trail_loss import TrailLoss, TrailLossOutput
from trail.utils.logging import get_logger

logger = get_logger(__name__)


class TrailTrainer:
    """Manages a single training epoch and validation step for TRAIL.

    Handles gradient accumulation, automatic mixed precision, and per-step
    metric logging. All heavy orchestration (multi-epoch loop, checkpoint
    saving, W&B init) lives in ``scripts/train.py``; this class contains
    only the inner-loop logic to keep it unit-testable.

    Args:
        model:          The encoder + classifier model.
        loss_fn:        A configured :class:`~trail.losses.TrailLoss`.
        optimizer:      AdamW optimiser.
        scheduler:      Learning rate scheduler.
        device:         Torch device string.
        grad_accum:     Number of steps to accumulate gradients over.
        max_grad_norm:  Gradient clipping norm. Default 1.0.
        use_fp16:       If ``True``, use FP16 AMP.
        use_bf16:       If ``True``, use BF16 AMP (mutually exclusive with fp16).
        log_every_n:    Log loss to logger every N optimiser steps.

    Example::
        trainer = TrailTrainer(model, loss_fn, optimizer, scheduler, device="cuda")
        metrics = trainer.train_epoch(train_loader)
        val_metrics = trainer.validate(val_loader, metric_fns)
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: TrailLoss,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        device: str = "cuda",
        grad_accum: int = 1,
        max_grad_norm: float = 1.0,
        use_fp16: bool = False,
        use_bf16: bool = False,
        log_every_n: int = 50,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.grad_accum = grad_accum
        self.max_grad_norm = max_grad_norm
        self.log_every_n = log_every_n

        if use_fp16 and use_bf16:
            raise ValueError("use_fp16 and use_bf16 are mutually exclusive.")
        self.amp_dtype: Optional[torch.dtype] = None
        if use_fp16:
            self.amp_dtype = torch.float16
        elif use_bf16:
            self.amp_dtype = torch.bfloat16

        self.scaler: Optional[GradScaler] = (
            GradScaler() if use_fp16 else None
        )

        self.model.to(device)

    def train_epoch(
        self,
        loader: DataLoader,  # type: ignore[type-arg]
    ) -> dict[str, float]:
        """Run one training epoch over ``loader``.

        Args:
            loader: Training data loader producing ``TrailBatch`` dicts.

        Returns:
            Dictionary of mean losses for the epoch:
            ``loss/total``, ``loss/task``, ``loss/align``,
            ``loss/calib``, ``loss/ent``.
        """
        self.model.train()
        running: dict[str, float] = {
            "loss/total": 0.0,
            "loss/task": 0.0,
            "loss/align": 0.0,
            "loss/calib": 0.0,
            "loss/ent": 0.0,
        }
        num_batches = 0
        opt_step = 0

        self.optimizer.zero_grad()

        for step, batch in enumerate(loader):
            batch = {
                k: v.to(self.device) if isinstance(v, Tensor) else v
                for k, v in batch.items()
            }

            # ── Forward pass ──────────────────────────────────────────
            with autocast(
                device_type="cuda",
                dtype=self.amp_dtype,
                enabled=self.amp_dtype is not None,
            ):
                loss_output = self._forward_batch(batch)

            scaled_loss = loss_output.total / self.grad_accum

            # ── Backward pass ─────────────────────────────────────────
            if self.scaler is not None:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            # ── Gradient accumulation step ────────────────────────────
            if (step + 1) % self.grad_accum == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.scheduler.step()
                self.optimizer.zero_grad()
                opt_step += 1

                if opt_step % self.log_every_n == 0:
                    logger.debug(
                        "Step %d | total=%.4f task=%.4f align=%.4f "
                        "calib=%.4f ent=%.4f",
                        opt_step,
                        loss_output.total.item(),
                        loss_output.task.item(),
                        loss_output.align.item(),
                        loss_output.calib.item(),
                        loss_output.ent.item(),
                    )

            for k, v in loss_output.as_dict().items():
                running[k] += v
            num_batches += 1

        if num_batches == 0:
            return running
        return {k: v / num_batches for k, v in running.items()}

    def _forward_batch(self, batch: dict[str, Any]) -> TrailLossOutput:
        """Perform a forward pass and compute TRAIL loss.

        Args:
            batch: Collated batch dictionary from :class:`~trail.data.TrailCollator`.

        Returns:
            :class:`~trail.losses.TrailLossOutput` with all four loss terms.
        """
        input_ids: Tensor = batch["input_ids"]
        attention_mask: Tensor = batch["attention_mask"]
        labels: Tensor = batch["labels"]

        # Source-language logits and representations
        logits: Tensor = self.model(input_ids, attention_mask)
        src_repr: Optional[Tensor] = None
        tgt_repr: Optional[Tensor] = None

        # Parallel English representations (for alignment loss)
        if (
            self.loss_fn.lambda_align > 0.0
            and batch.get("parallel_en_input_ids") is not None
        ):
            par_ids: Tensor = batch["parallel_en_input_ids"]
            par_mask: Tensor = batch["parallel_en_attention_mask"]
            src_repr = self.model.get_representation(input_ids, attention_mask)
            tgt_repr = self.model.get_representation(par_ids, par_mask)
        else:
            src_repr = None
            tgt_repr = None

        return self.loss_fn(
            logits=logits,
            labels=labels,
            src_repr=src_repr,
            tgt_repr=tgt_repr,
            end_positions=batch.get("end_positions"),
        )

    @torch.no_grad()
    def validate(
        self,
        loader: DataLoader,  # type: ignore[type-arg]
        return_predictions: bool = True,
    ) -> dict[str, Any]:
        """Run evaluation over ``loader``.

        Args:
            loader:              Validation or test data loader.
            return_predictions:  If ``True``, also return raw predictions
                and confidence arrays for metric computation.

        Returns:
            Dictionary with keys ``val_loss``, and optionally
            ``confidences``, ``correctness``, ``predictions``.
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        all_confidences: list[Tensor] = []
        all_preds: list[Tensor] = []
        all_labels: list[Tensor] = []
        all_tgt_preds: list[Tensor] = []
        all_noisy_preds: list[Tensor] = []

        orig_lambda_align = getattr(self.loss_fn, "lambda_align", 0.0)
        if orig_lambda_align > 0.0:
            self.loss_fn.lambda_align = 0.0

        task = getattr(self.model, "task", "sentiment")

        try:
            for batch in loader:
                batch = {
                    k: v.to(self.device) if isinstance(v, Tensor) else v
                    for k, v in batch.items()
                }

                input_ids: Tensor = batch["input_ids"]
                attention_mask: Tensor = batch["attention_mask"]
                labels: Tensor = batch["labels"]

                with autocast(
                    device_type="cuda",
                    dtype=self.amp_dtype,
                    enabled=self.amp_dtype is not None,
                ):
                    logits: Tensor = self.model(input_ids, attention_mask)
                    loss_out = self.loss_fn(logits=logits, labels=labels)

                    # Compute predictions for parallel English if present
                    par_ids = batch.get("parallel_en_input_ids")
                    if par_ids is not None:
                        par_mask = batch["parallel_en_attention_mask"]
                        par_logits = self.model(par_ids, par_mask)
                    else:
                        par_logits = None

                    # Compute predictions for noisy inputs if present
                    noisy_ids = batch.get("noisy_input_ids")
                    if noisy_ids is not None:
                        noisy_mask = batch["noisy_attention_mask"]
                        noisy_logits = self.model(noisy_ids, noisy_mask)
                    else:
                        noisy_logits = None

                total_loss += loss_out.total.item()
                num_batches += 1

                if return_predictions:
                    if task == "sentiment":
                        probs = torch.softmax(logits.float(), dim=-1)
                        confs, preds = probs.max(dim=-1)
                        all_confidences.append(confs.cpu())
                        all_preds.append(preds.cpu())
                        all_labels.append(labels.cpu())

                        if par_logits is not None:
                            all_tgt_preds.append(par_logits.argmax(dim=-1).cpu())
                        if noisy_logits is not None:
                            all_noisy_preds.append(noisy_logits.argmax(dim=-1).cpu())

                    elif task == "qa":
                        logits_start = logits[:, :, 0]
                        probs = torch.softmax(logits_start.float(), dim=-1)
                        confs, preds = probs.max(dim=-1)
                        all_confidences.append(confs.cpu())
                        all_preds.append(preds.cpu())
                        all_labels.append(labels.cpu())

                        if par_logits is not None:
                            all_tgt_preds.append(par_logits[:, :, 0].argmax(dim=-1).cpu())
                        if noisy_logits is not None:
                            all_noisy_preds.append(noisy_logits[:, :, 0].argmax(dim=-1).cpu())

                    elif task == "mt":
                        active = (attention_mask == 1)
                        flat_logits = logits[active]
                        flat_labels = labels[active]
                        probs = torch.softmax(flat_logits.float(), dim=-1)
                        confs, preds = probs.max(dim=-1)
                        all_confidences.append(confs.cpu())
                        all_preds.append(preds.cpu())
                        all_labels.append(flat_labels.cpu())

                        if noisy_logits is not None:
                            noisy_active = (batch["noisy_attention_mask"] == 1)
                            noisy_preds = noisy_logits[noisy_active].argmax(dim=-1)
                            if len(noisy_preds) < len(preds):
                                pad_len = len(preds) - len(noisy_preds)
                                noisy_preds = torch.cat([noisy_preds, torch.zeros(pad_len, dtype=torch.long, device=noisy_preds.device)])
                            elif len(noisy_preds) > len(preds):
                                noisy_preds = noisy_preds[:len(preds)]
                            all_noisy_preds.append(noisy_preds.cpu())

        finally:
            if orig_lambda_align > 0.0:
                self.loss_fn.lambda_align = orig_lambda_align

        result: dict[str, Any] = {
            "val_loss": total_loss / max(num_batches, 1),
        }

        if return_predictions:
            confidences = torch.cat(all_confidences).numpy()
            predictions = torch.cat(all_preds).numpy()
            labels_np = torch.cat(all_labels).numpy()
            result["confidences"] = confidences
            result["predictions"] = predictions
            result["labels"] = labels_np
            result["correctness"] = (predictions == labels_np).astype(float)

            if all_tgt_preds:
                result["tgt_predictions"] = torch.cat(all_tgt_preds).numpy()
            if all_noisy_preds:
                result["noisy_predictions"] = torch.cat(all_noisy_preds).numpy()

        return result
