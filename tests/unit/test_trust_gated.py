"""Unit tests for TrustGatedPredictor."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.conftest import TinyClassifier
from trail.inference.trust_gated import ABSTAIN_LABEL, TrustGatedPredictor


def _make_predictor(threshold: float = 0.7) -> TrustGatedPredictor:
    """Create a TrustGatedPredictor with a TinyClassifier on CPU."""
    model = TinyClassifier()
    model.eval()
    return TrustGatedPredictor(model=model, threshold=threshold, device="cpu")


def _make_batch(n: int = 16, seq_len: int = 32) -> tuple:
    """Synthetic input_ids and attention_mask for testing."""
    torch.manual_seed(0)
    input_ids = torch.randint(1, 1000, (n, seq_len))
    attention_mask = torch.ones(n, seq_len, dtype=torch.long)
    return input_ids, attention_mask


class TestTrustGatedPredictor:
    """Tests for :class:`~trail.inference.trust_gated.TrustGatedPredictor`."""

    def test_predict_returns_three_tensors(self) -> None:
        """predict() must return (predictions, confidences, abstain_mask)."""
        predictor = _make_predictor(threshold=0.0)  # accept everything
        ids, mask = _make_batch()
        preds, confs, abstain = predictor.predict(ids, mask)
        assert preds.shape == (16,)
        assert confs.shape == (16,)
        assert abstain.shape == (16,)

    def test_all_abstain_below_threshold(self) -> None:
        """threshold=1.0 must cause all predictions to be ABSTAIN."""
        predictor = _make_predictor(threshold=1.0)
        ids, mask = _make_batch()
        preds, confs, abstain = predictor.predict(ids, mask)
        assert abstain.all(), "All predictions should be abstained at threshold=1.0"
        assert (preds == ABSTAIN_LABEL).all()

    def test_none_abstain_at_zero_threshold(self) -> None:
        """threshold=0.0 must cause zero abstentions."""
        predictor = _make_predictor(threshold=0.0)
        ids, mask = _make_batch()
        preds, confs, abstain = predictor.predict(ids, mask)
        assert not abstain.any(), "No predictions should be abstained at threshold=0.0"
        assert (preds != ABSTAIN_LABEL).all()

    def test_confidences_in_zero_one_range(self) -> None:
        """All confidence values must be in [0, 1]."""
        predictor = _make_predictor(threshold=0.5)
        ids, mask = _make_batch()
        _, confs, _ = predictor.predict(ids, mask)
        assert confs.min().item() >= 0.0
        assert confs.max().item() <= 1.0

    def test_predict_without_threshold_raises(self) -> None:
        """Calling predict() without a threshold must raise RuntimeError."""
        model = TinyClassifier()
        predictor = TrustGatedPredictor(model=model, threshold=None, device="cpu")
        ids, mask = _make_batch()
        with pytest.raises(RuntimeError, match="Threshold"):
            predictor.predict(ids, mask)

    def test_calibrate_threshold_achieves_coverage(self) -> None:
        """After calibration, actual coverage must be >= min_coverage - 0.01."""
        predictor = _make_predictor(threshold=None)
        ids, mask = _make_batch(n=100)
        with torch.no_grad():
            logits = predictor.model(ids, mask)
        probs = torch.softmax(logits, dim=-1)
        val_confs = probs.max(dim=-1).values.numpy()
        val_labels = np.zeros(100, dtype=np.int64)

        min_coverage = 0.80
        tau = predictor.calibrate_threshold(val_confs, val_labels, min_coverage)

        actual_coverage = float((val_confs >= tau).sum()) / len(val_confs)
        assert actual_coverage >= min_coverage - 0.01, (
            f"Coverage {actual_coverage:.2%} below target {min_coverage:.0%}."
        )
        assert predictor.threshold == tau

    def test_calibrate_threshold_invalid_coverage_raises(self) -> None:
        """min_coverage outside (0, 1] must raise ValueError."""
        predictor = _make_predictor()
        with pytest.raises(ValueError, match="min_coverage"):
            predictor.calibrate_threshold(
                np.array([0.8, 0.9]), np.array([0, 1]), min_coverage=0.0
            )

    def test_coverage_accuracy_curve_shape(self) -> None:
        """coverage_accuracy_curve() must return arrays of length n_points."""
        predictor = _make_predictor(threshold=0.5)
        np.random.seed(0)
        n = 100
        confs = np.random.uniform(0.5, 1.0, n)
        labels = np.random.randint(0, 3, n)
        preds = np.random.randint(0, 3, n)
        coverages, accs = predictor.coverage_accuracy_curve(
            confs, labels, preds, n_points=50
        )
        assert len(coverages) == 50
        assert len(accs) == 50

    def test_coverage_accuracy_curve_sorted_by_coverage(self) -> None:
        """Returned (coverages, accuracies) must be sorted by ascending coverage."""
        predictor = _make_predictor(threshold=0.5)
        np.random.seed(1)
        confs = np.random.uniform(0.5, 1.0, 100)
        labels = np.random.randint(0, 3, 100)
        preds = np.random.randint(0, 3, 100)
        coverages, _ = predictor.coverage_accuracy_curve(confs, labels, preds)
        assert np.all(np.diff(coverages) >= -1e-9), (
            "Coverage values are not sorted in ascending order."
        )

    def test_selective_accuracy_at_full_coverage(self) -> None:
        """Selective accuracy at threshold=0.0 must equal full accuracy."""
        predictor = _make_predictor(threshold=0.0)
        np.random.seed(2)
        n = 100
        confs = np.random.uniform(0.5, 1.0, n)
        labels = np.random.randint(0, 3, n)
        preds = np.random.randint(0, 3, n)
        sel_acc, coverage = predictor.selective_accuracy(confs, labels, preds, tau=0.0)
        full_acc = float((preds == labels).mean())
        assert abs(sel_acc - full_acc) < 1e-9
        assert abs(coverage - 1.0) < 1e-9

    def test_abstain_label_constant(self) -> None:
        """ABSTAIN class variable must be -1."""
        assert TrustGatedPredictor.ABSTAIN == -1
        assert ABSTAIN_LABEL == -1

    def test_selective_accuracy_no_threshold_raises(self) -> None:
        """selective_accuracy() without threshold must raise RuntimeError."""
        model = TinyClassifier()
        predictor = TrustGatedPredictor(model=model, threshold=None, device="cpu")
        with pytest.raises(RuntimeError, match="No threshold set"):
            predictor.selective_accuracy(
                np.array([0.8]), np.array([0]), np.array([0])
            )
