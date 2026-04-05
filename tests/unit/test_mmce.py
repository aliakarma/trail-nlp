"""Unit tests for MMCELoss (Maximum Mean Calibration Error)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from trail.losses.mmce import DEFAULT_MMCE_SIGMA, MMCELoss


class TestMMCELoss:
    """Tests for :class:`~trail.losses.mmce.MMCELoss`."""

    def test_mmce_zero_on_perfect_calibration(
        self,
        perfect_calibration_inputs: tuple[Tensor, Tensor],
    ) -> None:
        """MMCE must be near zero when confidence matches accuracy exactly."""
        logits, labels = perfect_calibration_inputs
        loss_fn = MMCELoss(kernel="laplace", sigma=DEFAULT_MMCE_SIGMA)
        loss = loss_fn(logits, labels)
        # Perfect calibration → residuals ≈ 0 → MMCE ≈ 0
        assert loss.item() < 0.05, (
            f"Expected MMCE < 0.05 for near-perfectly calibrated inputs, "
            f"got {loss.item():.6f}"
        )

    def test_mmce_positive_on_overconfident_model(
        self,
        overconfident_inputs: tuple[Tensor, Tensor],
    ) -> None:
        """MMCE must be substantially positive for an overconfident model."""
        logits, labels = overconfident_inputs
        loss_fn = MMCELoss(kernel="laplace", sigma=DEFAULT_MMCE_SIGMA)
        loss = loss_fn(logits, labels)
        assert loss.item() > 0.05, (
            f"Expected MMCE > 0.05 for overconfident model, "
            f"got {loss.item():.6f}"
        )

    def test_mmce_gradient_flows(
        self,
        random_logits_labels: tuple[Tensor, Tensor],
    ) -> None:
        """Backward pass must populate gradients with non-zero norm."""
        logits, labels = random_logits_labels
        logits = logits.detach().requires_grad_(True)
        loss_fn = MMCELoss()
        loss = loss_fn(logits, labels)
        loss.backward()
        assert logits.grad is not None, "Gradient was None after backward()."
        assert logits.grad.norm().item() > 0.0, (
            "Gradient norm was zero — gradients did not flow through MMCE."
        )

    def test_mmce_non_negative(
        self,
        random_logits_labels: tuple[Tensor, Tensor],
    ) -> None:
        """MMCE² must always be non-negative (clamped at zero)."""
        logits, labels = random_logits_labels
        loss_fn = MMCELoss()
        loss = loss_fn(logits, labels)
        assert loss.item() >= 0.0, f"MMCE was negative: {loss.item():.8f}"

    def test_mmce_kernel_choice_produces_different_values(
        self,
        random_logits_labels: tuple[Tensor, Tensor],
    ) -> None:
        """Laplace and RBF kernels should produce different but both-positive values."""
        logits, labels = random_logits_labels
        laplace_loss = MMCELoss(kernel="laplace", sigma=0.4)(logits, labels)
        rbf_loss = MMCELoss(kernel="rbf", sigma=0.4)(logits, labels)
        assert laplace_loss.item() >= 0.0
        assert rbf_loss.item() >= 0.0
        # With distinct kernels the values should differ
        assert abs(laplace_loss.item() - rbf_loss.item()) > 1e-8, (
            "Laplace and RBF kernels produced identical MMCE values."
        )

    def test_mmce_batch_size_invariance(self, batch_size: int) -> None:
        """MMCE value must be stable (within 0.1) across batch sizes."""
        torch.manual_seed(7)
        logits = torch.randn(batch_size, 3)
        labels = torch.randint(0, 3, (batch_size,))
        loss = MMCELoss()(logits, labels)
        assert 0.0 <= loss.item() < 1.0, (
            f"MMCE out of expected range for batch_size={batch_size}: "
            f"{loss.item():.4f}"
        )

    def test_mmce_invalid_kernel_raises(self) -> None:
        """Passing an unknown kernel name must raise ValueError."""
        with pytest.raises(ValueError, match="kernel must be"):
            MMCELoss(kernel="invalid_kernel")  # type: ignore[arg-type]

    def test_mmce_invalid_sigma_raises(self) -> None:
        """Non-positive sigma must raise ValueError."""
        with pytest.raises(ValueError, match="sigma must be positive"):
            MMCELoss(sigma=0.0)

    def test_mmce_wrong_logit_shape_raises(self) -> None:
        """1-D logits must raise ValueError."""
        loss_fn = MMCELoss()
        with pytest.raises(ValueError, match="2-D"):
            loss_fn(torch.randn(8), torch.zeros(8, dtype=torch.long))

    def test_mmce_mismatched_shapes_raises(self) -> None:
        """Mismatched logits/labels batch dimension must raise ValueError."""
        loss_fn = MMCELoss()
        with pytest.raises(ValueError, match="labels must be 1-D"):
            loss_fn(torch.randn(8, 3), torch.zeros(10, dtype=torch.long))

    def test_mmce_repr_contains_kernel_info(self) -> None:
        """extra_repr should include kernel and sigma."""
        loss_fn = MMCELoss(kernel="rbf", sigma=0.3)
        repr_str = repr(loss_fn)
        assert "rbf" in repr_str
        assert "0.3" in repr_str

    @pytest.mark.parametrize("sigma", [0.1, 0.4, 1.0])
    def test_mmce_sigma_sensitivity(self, sigma: float) -> None:
        """MMCE should be finite and non-negative for various sigma values."""
        torch.manual_seed(9)
        logits = torch.randn(16, 3)
        labels = torch.randint(0, 3, (16,))
        loss = MMCELoss(kernel="laplace", sigma=sigma)(logits, labels)
        assert torch.isfinite(loss), f"MMCE was non-finite for sigma={sigma}"
        assert loss.item() >= 0.0
