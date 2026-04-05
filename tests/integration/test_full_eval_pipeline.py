"""Integration tests for the full evaluation pipeline."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from tests.conftest import TinyClassifier
from trail.inference.trust_gated import TrustGatedPredictor
from trail.metrics.trust_index import TrustIndex
from trail.utils.io import save_json


class TestFullEvalPipeline:
    """End-to-end evaluation pipeline integration tests."""

    def _get_model_predictions(
        self,
        n: int = 50,
        k: int = 3,
        seq_len: int = 16,
    ) -> tuple:
        """Run TinyClassifier forward pass and return confidence/prediction arrays."""
        torch.manual_seed(0)
        model = TinyClassifier(num_labels=k)
        model.eval()
        input_ids = torch.randint(1, 1000, (n, seq_len))
        attention_mask = torch.ones(n, seq_len, dtype=torch.long)

        with torch.no_grad():
            logits = model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=-1)
        confs, preds = probs.max(dim=-1)
        labels = torch.randint(0, k, (n,))
        correct = (preds == labels).float()
        return (
            confs.numpy(), preds.numpy(), labels.numpy(), correct.numpy()
        )

    def test_trust_index_from_predictions_pipeline(self) -> None:
        """Full TI computation pipeline must return values in [0, 1]."""
        confs, preds, labels, correct = self._get_model_predictions(n=100)
        preds_list = preds.tolist()

        ti = TrustIndex(weights=(1 / 3, 1 / 3, 1 / 3), n_bins=15)
        result = ti.from_predictions(
            confidences=confs,
            correctness=correct,
            src_preds=preds_list,
            tgt_preds=preds_list,
            clean_preds=preds_list,
            noisy_preds=preds_list,
        )

        assert 0.0 <= result.trust_index <= 1.0
        assert 0.0 <= result.ece <= 1.0
        assert 0.0 <= result.consistency <= 1.0
        assert 0.0 <= result.robustness <= 1.0

    def test_results_json_schema(self) -> None:
        """Results JSON must contain all required schema fields."""
        from trail.utils.io import build_results_record, save_json

        record = build_results_record(
            run_name="xlmr_trail_saraiki_seed42",
            model="xlmr",
            loss_variant="trail",
            language="saraiki",
            seed=42,
            metrics={
                "accuracy": 73.1,
                "ece": 0.06,
                "consistency": 0.90,
                "robustness": 0.88,
                "trust_index": 0.907,
            },
            per_task_metrics={
                "qa": {"accuracy": 74.2, "f1": 68.3},
                "sentiment": {"accuracy": 88.2},
            },
            trust_gated={
                "threshold": 0.73,
                "coverage": 0.80,
                "selective_accuracy": 88.2,
            },
            training_info={
                "total_epochs": 5,
                "best_epoch": 4,
                "train_time_hours": 1.2,
                "hardware": "1x A100 40GB",
            },
        )

        required_keys = {
            "run_name", "model", "loss_variant", "language", "seed",
            "timestamp", "metrics", "per_task_metrics", "trust_gated", "training",
        }
        assert required_keys.issubset(set(record.keys()))

        metric_keys = {"accuracy", "ece", "consistency", "robustness", "trust_index"}
        assert metric_keys.issubset(set(record["metrics"].keys()))

    def test_save_load_results_roundtrip(self) -> None:
        """Saved results JSON must be loadable and identical after round-trip."""
        from trail.utils.io import build_results_record, load_json, save_json

        record = build_results_record(
            run_name="test_run",
            model="xlmr",
            loss_variant="trail",
            language="saraiki",
            seed=42,
            metrics={"trust_index": 0.907, "ece": 0.06},
            per_task_metrics={},
            trust_gated={"threshold": 0.73, "coverage": 0.8, "selective_accuracy": 88.2},
            training_info={"total_epochs": 5},
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"
            save_json(record, path)
            loaded = load_json(path)

        assert loaded["run_name"] == record["run_name"]
        assert abs(loaded["metrics"]["trust_index"] - 0.907) < 1e-9

    def test_trust_gated_pipeline_with_calibration(self) -> None:
        """End-to-end: predict → calibrate → selective_accuracy."""
        torch.manual_seed(1)
        n = 100
        seq_len = 16
        k = 3

        model = TinyClassifier(num_labels=k)
        model.eval()

        val_ids = torch.randint(1, 1000, (n, seq_len))
        val_mask = torch.ones(n, seq_len, dtype=torch.long)
        val_labels = torch.randint(0, k, (n,))

        predictor = TrustGatedPredictor(model=model, device="cpu")

        with torch.no_grad():
            logits = model(val_ids, val_mask)
        probs = torch.softmax(logits, dim=-1)
        val_confs = probs.max(dim=-1).values.numpy()

        tau = predictor.calibrate_threshold(
            val_confs, val_labels.numpy(), min_coverage=0.80
        )
        assert 0.0 <= tau <= 1.0

        test_ids = torch.randint(1, 1000, (n, seq_len))
        test_mask = torch.ones(n, seq_len, dtype=torch.long)
        test_labels = torch.randint(0, k, (n,))

        preds, confs, abstain = predictor.predict(test_ids, test_mask)

        coverage = float((~abstain).float().mean())
        assert coverage >= 0.0 and coverage <= 1.0

        sel_acc, sel_cov = predictor.selective_accuracy(
            confs.numpy(), test_labels.numpy(), preds.numpy()
        )
        assert 0.0 <= sel_acc <= 1.0
        assert 0.0 <= sel_cov <= 1.0

    def test_ece_and_ti_consistency_with_fixture_values(self) -> None:
        """TI formula must match manual computation for fixture values."""
        ece, cons, rob = 0.06, 0.90, 0.88
        ti_fn = TrustIndex(weights=(1 / 3, 1 / 3, 1 / 3))
        computed = ti_fn(ece=ece, consistency=cons, robustness=rob)
        manual = (1 / 3) * (1 - ece) + (1 / 3) * cons + (1 / 3) * rob
        assert abs(computed - manual) < 1e-9

    def test_coverage_accuracy_curve_at_full_coverage_equals_baseline(self) -> None:
        """At τ=0 (full coverage), selective accuracy must equal standard accuracy."""
        torch.manual_seed(2)
        n = 50
        model = TinyClassifier(num_labels=3)
        model.eval()
        predictor = TrustGatedPredictor(model=model, threshold=0.0, device="cpu")

        ids = torch.randint(1, 1000, (n, 16))
        mask = torch.ones(n, 16, dtype=torch.long)
        labels = torch.randint(0, 3, (n,))

        with torch.no_grad():
            logits = model(ids, mask)
        probs = torch.softmax(logits, dim=-1)
        confs, preds = probs.max(dim=-1)

        sel_acc, coverage = predictor.selective_accuracy(
            confs.numpy(), labels.numpy(), preds.numpy(), tau=0.0
        )
        full_acc = float((preds == labels).float().mean())
        assert abs(sel_acc - full_acc) < 1e-6
        assert abs(coverage - 1.0) < 1e-6
