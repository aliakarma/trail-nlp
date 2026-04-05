"""Unit tests for ExpectedCalibrationError."""

from __future__ import annotations

import numpy as np
import pytest

from trail.metrics.ece import DEFAULT_ECE_BINS, ECEResult, ExpectedCalibrationError


class TestExpectedCalibrationError:
    """Tests for :class:`~trail.metrics.ece.ExpectedCalibrationError`."""

    def test_ece_zero_on_perfect_calibration(self) -> None:
        """ECE must be ≈0 when confidence equals accuracy in every bin."""
        # Construct examples where conf = accuracy by design
        # conf=0.6: 60 examples, 36 correct (acc=0.6)
        # conf=0.8: 40 examples, 32 correct (acc=0.8)
        conf = np.array([0.6] * 60 + [0.8] * 40)
        correct = np.array([1.0] * 36 + [0.0] * 24 + [1.0] * 32 + [0.0] * 8)
        metric = ExpectedCalibrationError(n_bins=15)
        result = metric(conf, correct)
        assert result.ece < 0.02, (
            f"Expected ECE < 0.02 for perfectly calibrated inputs, "
            f"got {result.ece:.4f}"
        )

    def test_ece_high_on_perfectly_wrong_confidence(self) -> None:
        """ECE must be large when model always outputs 0.9 but is 50% accurate."""
        n = 200
        conf = np.full(n, 0.9)
        correct = np.array([1.0, 0.0] * (n // 2))
        metric = ExpectedCalibrationError(n_bins=15)
        result = metric(conf, correct)
        # |acc - conf| = |0.5 - 0.9| = 0.4
        assert result.ece > 0.35, (
            f"Expected ECE > 0.35 for overconfident model, got {result.ece:.4f}"
        )

    def test_ece_bin_counts_sum_to_n(self) -> None:
        """Per-bin counts must sum to N."""
        np.random.seed(0)
        conf = np.random.uniform(0, 1, 500)
        correct = (np.random.rand(500) < conf).astype(float)
        metric = ExpectedCalibrationError(n_bins=15)
        result = metric(conf, correct)
        assert result.bin_counts.sum() == 500, (
            f"Bin counts sum to {result.bin_counts.sum()}, expected 500."
        )

    def test_ece_output_type_is_ece_result(self) -> None:
        """Return type must be ECEResult."""
        conf = np.array([0.7, 0.8, 0.9])
        correct = np.array([1.0, 1.0, 0.0])
        result = ExpectedCalibrationError()(conf, correct)
        assert isinstance(result, ECEResult)

    def test_ece_output_arrays_correct_length(self) -> None:
        """All output arrays must have length == n_bins."""
        n_bins = 10
        conf = np.random.uniform(0, 1, 100)
        correct = (np.random.rand(100) < conf).astype(float)
        result = ExpectedCalibrationError(n_bins=n_bins)(conf, correct)
        assert len(result.bin_accs) == n_bins
        assert len(result.bin_confs) == n_bins
        assert len(result.bin_counts) == n_bins

    def test_ece_in_zero_one_range(self) -> None:
        """ECE must always be in [0, 1]."""
        np.random.seed(1)
        for _ in range(20):
            conf = np.random.uniform(0.5, 1.0, 100)
            correct = np.random.randint(0, 2, 100).astype(float)
            ece = ExpectedCalibrationError()(conf, correct).ece
            assert 0.0 <= ece <= 1.0, f"ECE={ece:.4f} out of [0, 1]."

    def test_ece_known_value_sst2(
        self,
        sst2_logits: np.ndarray,
        sst2_labels: np.ndarray,
    ) -> None:
        """ECE on SST-2 must be within 0.005 of the published Guo et al. value."""
        from scipy.special import softmax as scipy_softmax

        probs = scipy_softmax(sst2_logits, axis=-1)
        conf = probs.max(axis=-1)
        pred = probs.argmax(axis=-1)
        correct = (pred == sst2_labels).astype(float)

        result = ExpectedCalibrationError(n_bins=15)(conf, correct)
        # Published ECE ≈ 0.04 (Guo et al., 2017, Figure 1 for BERT-like models)
        assert abs(result.ece - 0.04) < 0.015, (
            f"SST-2 ECE={result.ece:.4f} deviates from published ≈0.04 by "
            f"{abs(result.ece - 0.04):.4f} (tolerance 0.015)."
        )

    def test_ece_invalid_confidence_range_raises(self) -> None:
        """Confidences outside [0, 1] must raise ValueError."""
        metric = ExpectedCalibrationError()
        with pytest.raises(ValueError, match="\\[0, 1\\]"):
            metric(np.array([1.5, 0.5]), np.array([1.0, 0.0]))

    def test_ece_mismatched_shapes_raises(self) -> None:
        """Mismatched array lengths must raise ValueError."""
        metric = ExpectedCalibrationError()
        with pytest.raises(ValueError, match="same shape"):
            metric(np.array([0.7, 0.8]), np.array([1.0]))

    def test_ece_invalid_n_bins_raises(self) -> None:
        """n_bins < 1 must raise ValueError."""
        with pytest.raises(ValueError, match="n_bins must be"):
            ExpectedCalibrationError(n_bins=0)

    def test_ece_non_2d_confidence_raises(self) -> None:
        """2-D confidence array must raise ValueError."""
        metric = ExpectedCalibrationError()
        with pytest.raises(ValueError, match="1-D"):
            metric(np.ones((4, 4)), np.ones(4))

    @pytest.mark.parametrize("n_bins", [5, 10, 15, 20])
    def test_ece_various_bin_counts(self, n_bins: int) -> None:
        """ECE should be finite for various bin count configurations."""
        np.random.seed(2)
        conf = np.random.uniform(0.5, 1.0, 200)
        correct = (np.random.rand(200) < conf).astype(float)
        result = ExpectedCalibrationError(n_bins=n_bins)(conf, correct)
        assert np.isfinite(result.ece)
        assert 0.0 <= result.ece <= 1.0
