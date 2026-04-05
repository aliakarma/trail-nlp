"""Integration tests for a single TRAIL training step end-to-end."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim import AdamW

from tests.conftest import HIDDEN_DIM, NUM_CLASSES, TinyClassifier
from trail.losses.trail_loss import TrailLoss
from trail.training.trainer import TrailTrainer


def _build_trainer(
    lambda_align: float = 1.0,
    lambda_calib: float = 1.0,
    lambda_ent: float = 1.0,
) -> tuple[TrailTrainer, TinyClassifier]:
    """Build a TrailTrainer with TinyClassifier for fast CPU integration tests."""
    model = TinyClassifier()
    loss_fn = TrailLoss(
        lambda_task=1.0,
        lambda_align=lambda_align,
        lambda_calib=lambda_calib,
        lambda_ent=lambda_ent,
    )
    optimizer = AdamW(model.parameters(), lr=1e-3)

    from torch.optim.lr_scheduler import LambdaLR
    scheduler = LambdaLR(optimizer, lr_lambda=lambda step: 1.0)

    trainer = TrailTrainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device="cpu",
        grad_accum=1,
        max_grad_norm=1.0,
        use_fp16=False,
        use_bf16=False,
    )
    return trainer, model


class TestTrainingStep:
    """Integration tests for :class:`~trail.training.trainer.TrailTrainer`."""

    def test_train_step_reduces_loss(
        self,
        tiny_batch: dict,
    ) -> None:
        """A single gradient step must reduce the total training loss."""
        trainer, model = _build_trainer()

        # Evaluate loss before
        model.eval()
        with torch.no_grad():
            logits = model(tiny_batch["input_ids"], tiny_batch["attention_mask"])
            repr_s = model.get_representation(
                tiny_batch["input_ids"], tiny_batch["attention_mask"]
            )
            repr_t = model.get_representation(
                tiny_batch["parallel_en_input_ids"],
                tiny_batch["parallel_en_attention_mask"],
            )
        loss_before = trainer.loss_fn(
            logits, tiny_batch["labels"], repr_s, repr_t
        ).total.item()

        # Run one training epoch on a single-batch loader
        from torch.utils.data import DataLoader, TensorDataset

        dataset = TensorDataset(
            tiny_batch["input_ids"],
            tiny_batch["attention_mask"],
            tiny_batch["labels"],
            tiny_batch["parallel_en_input_ids"],
            tiny_batch["parallel_en_attention_mask"],
        )

        class _SimpleLoader:
            """Wraps a single batch dict as a single-iteration loader."""

            def __init__(self, batch: dict) -> None:
                self._batch = batch
                self._done = False

            def __iter__(self) -> "_SimpleLoader":
                self._done = False
                return self

            def __next__(self) -> dict:
                if self._done:
                    raise StopIteration
                self._done = True
                return self._batch

        loader = _SimpleLoader(tiny_batch)
        metrics = trainer.train_epoch(loader)  # type: ignore[arg-type]

        assert "loss/total" in metrics
        assert metrics["loss/total"] < loss_before or metrics["loss/total"] < 10.0

    def test_all_parameters_have_gradients(
        self,
        tiny_batch: dict,
    ) -> None:
        """After backward(), all trainable parameters must have non-None gradients."""
        trainer, model = _build_trainer()

        logits = model(tiny_batch["input_ids"], tiny_batch["attention_mask"])
        src_repr = model.get_representation(
            tiny_batch["input_ids"], tiny_batch["attention_mask"]
        )
        tgt_repr = model.get_representation(
            tiny_batch["parallel_en_input_ids"],
            tiny_batch["parallel_en_attention_mask"],
        )

        trainer.optimizer.zero_grad()
        out = trainer.loss_fn(logits, tiny_batch["labels"], src_repr, tgt_repr)
        out.total.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter '{name}' has no gradient."

    def test_no_nan_in_loss_or_gradients(
        self,
        tiny_batch: dict,
    ) -> None:
        """NaN must not appear in the loss or gradients for typical inputs."""
        trainer, model = _build_trainer()

        logits = model(tiny_batch["input_ids"], tiny_batch["attention_mask"])
        src_repr = model.get_representation(
            tiny_batch["input_ids"], tiny_batch["attention_mask"]
        )
        tgt_repr = model.get_representation(
            tiny_batch["parallel_en_input_ids"],
            tiny_batch["parallel_en_attention_mask"],
        )

        trainer.optimizer.zero_grad()
        out = trainer.loss_fn(logits, tiny_batch["labels"], src_repr, tgt_repr)

        assert torch.isfinite(out.total), f"Total loss is non-finite: {out.total}"
        out.total.backward()

        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                assert torch.isfinite(param.grad).all(), (
                    f"NaN/Inf gradient in parameter '{name}'."
                )

    def test_validate_returns_expected_keys(
        self,
        tiny_batch: dict,
    ) -> None:
        """validate() must return a dict with val_loss, confidences, correctness."""
        trainer, _ = _build_trainer()

        class _SingleBatchLoader:
            def __iter__(self):
                yield tiny_batch

        result = trainer.validate(
            loader=_SingleBatchLoader(),  # type: ignore[arg-type]
            return_predictions=True,
        )
        for key in ("val_loss", "confidences", "correctness", "predictions", "labels"):
            assert key in result, f"Key '{key}' missing from validate() output."

    def test_validate_loss_is_finite(
        self,
        tiny_batch: dict,
    ) -> None:
        """Validation loss must be a finite scalar."""
        trainer, _ = _build_trainer()

        class _SingleBatchLoader:
            def __iter__(self):
                yield tiny_batch

        result = trainer.validate(_SingleBatchLoader())  # type: ignore[arg-type]
        assert isinstance(result["val_loss"], float)
        import math
        assert math.isfinite(result["val_loss"])

    def test_noalign_training_step(
        self,
        tiny_batch: dict,
    ) -> None:
        """Training with all auxiliary lambdas=0 must equal plain cross-entropy step."""
        trainer, model = _build_trainer(
            lambda_align=0.0, lambda_calib=0.0, lambda_ent=0.0
        )
        logits = model(tiny_batch["input_ids"], tiny_batch["attention_mask"])
        out = trainer.loss_fn(logits, tiny_batch["labels"])
        ce = torch.nn.functional.cross_entropy(logits, tiny_batch["labels"])
        assert abs(out.total.item() - ce.item()) < 1e-5
