"""Unit tests for EntropyRegulariser."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from trail.losses.entropy_reg import EntropyRegulariser


class TestEntropyRegulariser:
    """Tests for :class:`~trail.losses.entropy_reg.EntropyRegulariser`."""

    def test_entropy_zero_on_uniform_distribution(self) -> None:
        """Negative entropy must be ≈ −log(K) for a uniform K-class distribution.

        Equivalently, minimising the loss is hardest when predictions are
        already maximally entropic, and the loss value at maximum entropy is
        −log(K).
        """
        K = 3
        n = 32
        # All logits equal → softmax is uniform → H = log(K)
        logits = torch.zeros(n, K)
        reg = EntropyRegulariser()
        loss = reg(logits)
        # L_ent = -H = -log(3) for uniform distribution
        expected = -math.log(K)
        assert abs(loss.item() - expected) < 1e-4, (
            f"Expected L_ent ≈ {expected:.4f} for uniform logits, "
            f"got {loss.item():.6f}"
        )

    def test_entropy_maximum_negative_on_one_hot(self) -> None:
        """Negative entropy must be ≈ 0 for near-one-hot distributions.

        When p ≈ [1, 0, 0], H(p) ≈ 0, so L_ent = -H ≈ 0.
        The loss is large and negative for high-entropy distributions and
        approaches 0 for one-hot distributions.
        """
        K = 3
        n = 32
        # Large logit on class 0 → near-one-hot
        logits = torch.zeros(n, K)
        logits[:, 0] = 20.0
        reg = EntropyRegulariser()
        loss = reg(logits)
        # -H → 0 as distribution approaches a Dirac delta
        assert abs(loss.item()) < 1e-3, (
            f"Expected L_ent ≈ 0 for near-one-hot logits, "
            f"got {loss.item():.6f}"
        )

    def test_entropy_uniform_less_than_one_hot(self) -> None:
        """Uniform distribution should give lower (more negative) loss than one-hot.

        Since L_ent = −H, and H(uniform) > H(one-hot),
        L_ent(uniform) < L_ent(one-hot) (more negative = higher entropy).
        """
        K = 3
        n = 32
        reg = EntropyRegulariser()
        uniform_loss = reg(torch.zeros(n, K)).item()
        onehot_logits = torch.zeros(n, K)
        onehot_logits[:, 0] = 20.0
        onehot_loss = reg(onehot_logits).item()
        assert uniform_loss < onehot_loss, (
            f"Uniform L_ent ({uniform_loss:.4f}) should be less than "
            f"one-hot L_ent ({onehot_loss:.4f})."
        )

    def test_entropy_gradient_flows(
        self,
        random_logits_labels: tuple[Tensor, Tensor],
    ) -> None:
        """Backward pass must produce non-zero gradients."""
        logits, _ = random_logits_labels
        logits = logits.detach().requires_grad_(True)
        loss = EntropyRegulariser()(logits)
        loss.backward()
        assert logits.grad is not None
        assert logits.grad.norm().item() > 0.0

    def test_entropy_non_positive(self) -> None:
        """L_ent = −H must always be ≤ 0 (entropy is non-negative)."""
        torch.manual_seed(5)
        for _ in range(20):
            logits = torch.randn(16, 4)
            loss = EntropyRegulariser()(logits).item()
            assert loss <= 0.0 + 1e-7, (
                f"L_ent = {loss:.6f} was positive — entropy cannot be negative."
            )

    def test_entropy_finite_on_extreme_logits(self) -> None:
        """Large logit values must not produce NaN or Inf."""
        logits = torch.tensor([[100.0, -100.0, -100.0]] * 8)
        loss = EntropyRegulariser()(logits)
        assert torch.isfinite(loss), f"L_ent was non-finite: {loss.item()}"

    def test_entropy_invalid_reduction_raises(self) -> None:
        """Unknown reduction string must raise ValueError."""
        with pytest.raises(ValueError, match="reduction must be"):
            EntropyRegulariser(reduction="none")  # type: ignore[arg-type]

    def test_entropy_wrong_shape_raises(self) -> None:
        """1-D logits must raise ValueError."""
        reg = EntropyRegulariser()
        with pytest.raises(ValueError, match="2-D"):
            reg(torch.randn(8))

    def test_entropy_sum_reduction(self) -> None:
        """Sum reduction must equal mean × N."""
        torch.manual_seed(6)
        logits = torch.randn(8, 3)
        mean_loss = EntropyRegulariser(reduction="mean")(logits).item()
        sum_loss = EntropyRegulariser(reduction="sum")(logits).item()
        assert abs(sum_loss - mean_loss * 8) < 1e-5

    @pytest.mark.parametrize("K", [2, 3, 5, 10])
    def test_entropy_maximum_equals_log_k(self, K: int) -> None:
        """Maximum entropy (−L_ent) equals log(K) for uniform K-class dist."""
        n = 16
        logits = torch.zeros(n, K)
        loss = EntropyRegulariser()(logits).item()
        expected_neg = -math.log(K)
        assert abs(loss - expected_neg) < 1e-4, (
            f"K={K}: expected L_ent={expected_neg:.4f}, got {loss:.6f}"
        )
