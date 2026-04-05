"""Unit tests for TrustIndex."""

from __future__ import annotations

import numpy as np
import pytest

from trail.metrics.trust_index import TrustIndex, TrustIndexResult


class TestTrustIndex:
    """Tests for :class:`~trail.metrics.trust_index.TrustIndex`."""

    def test_ti_maximum_value(self) -> None:
        """TI=1.0 when ECE=0, consistency=1, robustness=1."""
        ti = TrustIndex()
        score = ti(ece=0.0, consistency=1.0, robustness=1.0)
        assert abs(score - 1.0) < 1e-9, f"Expected TI=1.0, got {score:.8f}"

    def test_ti_minimum_value(self) -> None:
        """TI=0.0 when ECE=1, consistency=0, robustness=0."""
        ti = TrustIndex()
        score = ti(ece=1.0, consistency=0.0, robustness=0.0)
        assert abs(score - 0.0) < 1e-9, f"Expected TI=0.0, got {score:.8f}"

    def test_ti_paper_example_xlmr_trail(self) -> None:
        """Reproduce XLM-R TRAIL Trust Index from paper Table 1.

        ECE=0.06, Consistency=0.90, Robustness=0.88, equal weights → 0.907.
        """
        ti = TrustIndex(weights=(1 / 3, 1 / 3, 1 / 3))
        score = ti(ece=0.06, consistency=0.90, robustness=0.88)
        expected = (1 / 3) * (1 - 0.06) + (1 / 3) * 0.90 + (1 / 3) * 0.88
        assert abs(score - expected) < 1e-9
        assert abs(score - 0.9067) < 0.001, (
            f"Paper example TI={score:.4f}, expected ≈0.907."
        )

    def test_ti_paper_example_llama_trail(self) -> None:
        """Reproduce LLaMA-7B TRAIL Trust Index from paper Table 1.

        ECE=0.05, Consistency=0.91, Robustness=0.89 → 0.917.
        """
        ti = TrustIndex(weights=(1 / 3, 1 / 3, 1 / 3))
        score = ti(ece=0.05, consistency=0.91, robustness=0.89)
        assert abs(score - 0.9167) < 0.001, (
            f"Paper example TI={score:.4f}, expected ≈0.917."
        )

    def test_ti_paper_example_xlmr_noalign(self) -> None:
        """Reproduce XLM-R no-align Trust Index from paper Table 1.

        ECE=0.18, Consistency=0.74, Robustness=0.76 → 0.773.
        """
        ti = TrustIndex()
        score = ti(ece=0.18, consistency=0.74, robustness=0.76)
        assert abs(score - 0.773) < 0.001, (
            f"Paper no-align TI={score:.4f}, expected ≈0.773."
        )

    def test_ti_custom_weights(self) -> None:
        """Custom weights should correctly combine components."""
        ti = TrustIndex(weights=(0.5, 0.3, 0.2))
        ece, cons, rob = 0.1, 0.8, 0.7
        expected = 0.5 * (1 - ece) + 0.3 * cons + 0.2 * rob
        score = ti(ece=ece, consistency=cons, robustness=rob)
        assert abs(score - expected) < 1e-9

    def test_ti_weight_constraint_raises(self) -> None:
        """Weights not summing to 1.0 must raise ValueError."""
        with pytest.raises(ValueError, match="sum to 1.0"):
            TrustIndex(weights=(0.5, 0.5, 0.5))

    def test_ti_negative_weight_raises(self) -> None:
        """Negative weights must raise ValueError."""
        with pytest.raises(ValueError, match="non-negative"):
            TrustIndex(weights=(-0.1, 0.6, 0.5))

    def test_ti_component_out_of_range_raises(self) -> None:
        """Component values outside [0, 1] must raise ValueError."""
        ti = TrustIndex()
        with pytest.raises(ValueError, match="must be in"):
            ti(ece=1.5, consistency=0.8, robustness=0.7)
        with pytest.raises(ValueError, match="must be in"):
            ti(ece=0.1, consistency=-0.1, robustness=0.7)

    def test_ti_output_in_zero_one_range(self) -> None:
        """TI must lie in [0, 1] for all valid inputs."""
        ti = TrustIndex()
        np.random.seed(0)
        for _ in range(100):
            ece = np.random.uniform(0, 1)
            cons = np.random.uniform(0, 1)
            rob = np.random.uniform(0, 1)
            score = ti(ece=float(ece), consistency=float(cons), robustness=float(rob))
            assert 0.0 <= score <= 1.0, (
                f"TI={score:.4f} outside [0, 1] for ece={ece:.3f}, "
                f"cons={cons:.3f}, rob={rob:.3f}."
            )

    def test_ti_from_predictions_returns_trust_index_result(self) -> None:
        """from_predictions() must return a TrustIndexResult."""
        np.random.seed(1)
        n = 100
        confidences = np.random.uniform(0.5, 1.0, n)
        correctness = (np.random.rand(n) < confidences).astype(float)
        predictions = (correctness > 0.5).astype(int).tolist()

        ti = TrustIndex()
        result = ti.from_predictions(
            confidences=confidences,
            correctness=correctness,
            src_preds=predictions,
            tgt_preds=predictions,
            clean_preds=predictions,
            noisy_preds=predictions,
        )
        assert isinstance(result, TrustIndexResult)
        assert 0.0 <= result.trust_index <= 1.0
        assert 0.0 <= result.ece <= 1.0
        assert 0.0 <= result.consistency <= 1.0
        assert 0.0 <= result.robustness <= 1.0

    def test_ti_as_dict_has_all_keys(self) -> None:
        """as_dict() on TrustIndexResult must contain all four metric keys."""
        np.random.seed(2)
        n = 50
        conf = np.random.uniform(0.5, 1.0, n)
        correct = (np.random.rand(n) < conf).astype(float)
        preds = correct.astype(int).tolist()
        ti = TrustIndex()
        result = ti.from_predictions(conf, correct, preds, preds, preds, preds)
        d = result.as_dict()
        for key in ("trust_index", "ece", "consistency", "robustness"):
            assert key in d, f"Key '{key}' missing from TrustIndexResult.as_dict()."

    def test_ti_weights_property(self) -> None:
        """weights property must return the configured tuple."""
        w = (0.5, 0.3, 0.2)
        ti = TrustIndex(weights=w)
        assert ti.weights == w
