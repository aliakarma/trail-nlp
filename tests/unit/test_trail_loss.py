"""Unit tests for TrailLoss — the master multi-objective loss."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from trail.losses.trail_loss import TrailLoss, TrailLossOutput


class TestTrailLoss:
    """Tests for :class:`~trail.losses.trail_loss.TrailLoss`."""

    def _make_inputs(
        self, n: int = 16, k: int = 3, d: int = 32
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Construct synthetic logits, labels, and representations."""
        torch.manual_seed(42)
        logits = torch.randn(n, k)
        labels = torch.randint(0, k, (n,))
        src_repr = torch.randn(n, d)
        tgt_repr = torch.randn(n, d)
        return logits, labels, src_repr, tgt_repr

    def test_output_is_trail_loss_output(self) -> None:
        """Forward must return a TrailLossOutput dataclass."""
        logits, labels, src_repr, tgt_repr = self._make_inputs()
        loss_fn = TrailLoss()
        output = loss_fn(logits, labels, src_repr, tgt_repr)
        assert isinstance(output, TrailLossOutput)

    def test_components_sum_to_total(self) -> None:
        """total must equal task + align + calib + ent (within float tolerance)."""
        logits, labels, src_repr, tgt_repr = self._make_inputs()
        lam = 0.5
        loss_fn = TrailLoss(
            lambda_task=1.0, lambda_align=lam,
            lambda_calib=lam, lambda_ent=lam,
        )
        out = loss_fn(logits, labels, src_repr, tgt_repr)
        manual_total = out.task + out.align + out.calib + out.ent
        assert abs(out.total.item() - manual_total.item()) < 1e-5, (
            f"total={out.total.item():.6f} ≠ sum of components={manual_total.item():.6f}"
        )

    def test_zero_lambdas_equals_task_only(self) -> None:
        """Setting all auxiliary lambdas to 0 must equal plain cross-entropy."""
        logits, labels, _, _ = self._make_inputs()
        loss_fn = TrailLoss(
            lambda_task=1.0, lambda_align=0.0,
            lambda_calib=0.0, lambda_ent=0.0,
        )
        out = loss_fn(logits, labels)
        ce = torch.nn.functional.cross_entropy(logits, labels)
        assert abs(out.total.item() - ce.item()) < 1e-5, (
            f"TrailLoss with all-zero lambdas ({out.total.item():.6f}) "
            f"≠ cross_entropy ({ce.item():.6f})"
        )

    def test_align_term_zero_when_lambda_zero(self) -> None:
        """align component must be exactly 0 when lambda_align=0."""
        logits, labels, src_repr, tgt_repr = self._make_inputs()
        loss_fn = TrailLoss(lambda_align=0.0)
        out = loss_fn(logits, labels, src_repr, tgt_repr)
        assert out.align.item() == 0.0

    def test_calib_term_zero_when_lambda_zero(self) -> None:
        """calib component must be exactly 0 when lambda_calib=0."""
        logits, labels, src_repr, tgt_repr = self._make_inputs()
        loss_fn = TrailLoss(lambda_calib=0.0)
        out = loss_fn(logits, labels, src_repr, tgt_repr)
        assert out.calib.item() == 0.0

    def test_ent_term_zero_when_lambda_zero(self) -> None:
        """ent component must be exactly 0 when lambda_ent=0."""
        logits, labels, src_repr, tgt_repr = self._make_inputs()
        loss_fn = TrailLoss(lambda_ent=0.0)
        out = loss_fn(logits, labels, src_repr, tgt_repr)
        assert out.ent.item() == 0.0

    def test_backward_propagates_to_logits(self) -> None:
        """total.backward() must produce non-zero gradient on logits."""
        logits, labels, src_repr, tgt_repr = self._make_inputs()
        logits = logits.detach().requires_grad_(True)
        loss_fn = TrailLoss()
        out = loss_fn(logits, labels, src_repr, tgt_repr)
        out.total.backward()
        assert logits.grad is not None
        assert logits.grad.norm().item() > 0.0

    def test_missing_repr_with_nonzero_lambda_raises(self) -> None:
        """Providing None representations with lambda_align > 0 must raise."""
        logits, labels, _, _ = self._make_inputs()
        loss_fn = TrailLoss(lambda_align=1.0)
        with pytest.raises(ValueError, match="src_repr and tgt_repr must be provided"):
            loss_fn(logits, labels, src_repr=None, tgt_repr=None)

    def test_as_dict_has_all_keys(self) -> None:
        """as_dict() must contain all five expected loss keys."""
        logits, labels, src_repr, tgt_repr = self._make_inputs()
        out = TrailLoss()(logits, labels, src_repr, tgt_repr)
        d = out.as_dict()
        for key in ("loss/total", "loss/task", "loss/align", "loss/calib", "loss/ent"):
            assert key in d, f"Key '{key}' missing from as_dict() output."

    def test_as_dict_values_are_floats(self) -> None:
        """as_dict() values must be Python floats, not tensors."""
        logits, labels, src_repr, tgt_repr = self._make_inputs()
        out = TrailLoss()(logits, labels, src_repr, tgt_repr)
        for k, v in out.as_dict().items():
            assert isinstance(v, float), f"as_dict()['{k}'] is {type(v)}, expected float."

    def test_total_is_finite(
        self,
        random_logits_labels: tuple[Tensor, Tensor],
    ) -> None:
        """Total loss must be finite for typical random inputs."""
        logits, labels = random_logits_labels
        torch.manual_seed(0)
        src_repr = torch.randn(logits.shape[0], 64)
        tgt_repr = torch.randn(logits.shape[0], 64)
        out = TrailLoss()(logits, labels, src_repr, tgt_repr)
        assert torch.isfinite(out.total), f"total loss was non-finite: {out.total}"

    def test_lambda_scaling(self) -> None:
        """Doubling a lambda must double the corresponding weighted component."""
        logits, labels, src_repr, tgt_repr = self._make_inputs()
        out1 = TrailLoss(lambda_calib=1.0)(logits, labels, src_repr, tgt_repr)
        out2 = TrailLoss(lambda_calib=2.0)(logits, labels, src_repr, tgt_repr)
        # calib raw value = out.calib / lambda_calib
        raw1 = out1.calib.item() / 1.0
        raw2 = out2.calib.item() / 2.0
        assert abs(raw1 - raw2) < 1e-5, (
            f"Raw calib values differ across lambda scaling: {raw1:.6f} vs {raw2:.6f}"
        )

    def test_extra_repr_contains_lambdas(self) -> None:
        """extra_repr should include all four lambda values."""
        loss_fn = TrailLoss(lambda_align=0.5, lambda_calib=2.0)
        repr_str = repr(loss_fn)
        assert "lambda_align=0.5" in repr_str
        assert "lambda_calib=2.0" in repr_str
