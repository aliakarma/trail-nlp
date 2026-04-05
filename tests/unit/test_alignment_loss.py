"""Unit tests for AlignmentLoss (cosine alignment between parallel representations)."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from trail.losses.alignment import AlignmentLoss


class TestAlignmentLoss:
    """Tests for :class:`~trail.losses.alignment.AlignmentLoss`."""

    def test_alignment_zero_on_identical_representations(self) -> None:
        """Loss must be ≈0 when src and tgt representations are identical."""
        torch.manual_seed(0)
        repr_vec = torch.randn(16, 64)
        loss_fn = AlignmentLoss()
        loss = loss_fn(repr_vec, repr_vec)
        assert loss.item() < 1e-5, (
            f"Expected alignment loss ≈ 0 for identical representations, "
            f"got {loss.item():.8f}"
        )

    def test_alignment_maximum_on_opposite_representations(self) -> None:
        """Loss must be ≈2 when representations are exactly anti-parallel."""
        src = torch.zeros(8, 4)
        tgt = torch.zeros(8, 4)
        src[:, 0] = 1.0    # unit vector in +x
        tgt[:, 0] = -1.0   # unit vector in -x (anti-parallel)
        loss_fn = AlignmentLoss()
        loss = loss_fn(src, tgt)
        assert abs(loss.item() - 2.0) < 1e-5, (
            f"Expected alignment loss ≈ 2.0 for anti-parallel vectors, "
            f"got {loss.item():.6f}"
        )

    def test_alignment_approximately_one_on_orthogonal(self) -> None:
        """Loss must be ≈1 for orthogonal representations."""
        src = torch.zeros(8, 4)
        tgt = torch.zeros(8, 4)
        src[:, 0] = 1.0    # unit vector in x
        tgt[:, 1] = 1.0    # unit vector in y (orthogonal)
        loss_fn = AlignmentLoss()
        loss = loss_fn(src, tgt)
        assert abs(loss.item() - 1.0) < 1e-5, (
            f"Expected alignment loss ≈ 1.0 for orthogonal vectors, "
            f"got {loss.item():.6f}"
        )

    def test_alignment_gradient_flows(self) -> None:
        """Backward pass must produce non-zero gradients."""
        torch.manual_seed(1)
        src = torch.randn(8, 64, requires_grad=True)
        tgt = torch.randn(8, 64, requires_grad=True)
        loss_fn = AlignmentLoss()
        loss = loss_fn(src, tgt)
        loss.backward()
        assert src.grad is not None and src.grad.norm().item() > 0.0
        assert tgt.grad is not None and tgt.grad.norm().item() > 0.0

    def test_alignment_handles_unit_vectors(self) -> None:
        """Pre-normalised inputs should give identical results to raw inputs."""
        torch.manual_seed(2)
        raw_src = torch.randn(8, 64)
        raw_tgt = torch.randn(8, 64)
        norm_src = torch.nn.functional.normalize(raw_src, dim=-1)
        norm_tgt = torch.nn.functional.normalize(raw_tgt, dim=-1)
        loss_fn = AlignmentLoss()
        raw_loss = loss_fn(raw_src, raw_tgt).item()
        norm_loss = loss_fn(norm_src, norm_tgt).item()
        assert abs(raw_loss - norm_loss) < 1e-5, (
            f"Pre-normalised and raw inputs gave different losses: "
            f"{raw_loss:.6f} vs {norm_loss:.6f}"
        )

    def test_alignment_range(self) -> None:
        """Loss must lie in [0, 2] for any inputs."""
        torch.manual_seed(3)
        for _ in range(20):
            src = torch.randn(16, 32)
            tgt = torch.randn(16, 32)
            loss = AlignmentLoss()(src, tgt).item()
            assert 0.0 <= loss <= 2.0 + 1e-6, (
                f"AlignmentLoss={loss:.6f} outside [0, 2]."
            )

    def test_alignment_mismatched_shapes_raises(self) -> None:
        """Mismatched src/tgt shapes must raise ValueError."""
        loss_fn = AlignmentLoss()
        with pytest.raises(ValueError, match="identical shapes"):
            loss_fn(torch.randn(8, 64), torch.randn(4, 64))

    def test_alignment_non_2d_raises(self) -> None:
        """3-D input tensors must raise ValueError."""
        loss_fn = AlignmentLoss()
        with pytest.raises(ValueError, match="2-D"):
            loss_fn(torch.randn(8, 16, 64), torch.randn(8, 16, 64))

    def test_alignment_invalid_reduction_raises(self) -> None:
        """Unknown reduction must raise ValueError."""
        with pytest.raises(ValueError, match="reduction must be"):
            AlignmentLoss(reduction="invalid")  # type: ignore[arg-type]

    def test_alignment_sum_reduction(self) -> None:
        """Sum reduction must equal mean × batch_size."""
        torch.manual_seed(4)
        src = torch.randn(8, 32)
        tgt = torch.randn(8, 32)
        mean_loss = AlignmentLoss(reduction="mean")(src, tgt).item()
        sum_loss = AlignmentLoss(reduction="sum")(src, tgt).item()
        assert abs(sum_loss - mean_loss * 8) < 1e-5, (
            f"Sum ({sum_loss:.6f}) ≠ Mean×N ({mean_loss * 8:.6f})"
        )
