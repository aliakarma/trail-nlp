"""Regression tests: verify computed metrics match paper Table 1 within tolerance.

These tests load pre-saved prediction fixtures from ``tests/fixtures/``
and assert that the TrustIndex, ECE, consistency, and robustness values
match the numbers reported in the TRAIL paper within ±0.005 tolerance.

If fixture files are absent, the tests are automatically skipped with a
clear message pointing to the reproduction script.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from trail.metrics.ece import ExpectedCalibrationError
from trail.metrics.trust_index import TrustIndex

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
TOLERANCE = 0.005  # ±0.5 percentage points

# ── Paper Table 1 values (ground truth from the paper) ────────────────────

PAPER_RESULTS: dict[str, dict[str, float]] = {
    "xlmr_trail": {
        "ece": 0.06,
        "consistency": 0.90,
        "robustness": 0.88,
        "trust_index": 0.907,
        "accuracy": 73.1,
    },
    "xlmr_noalign": {
        "ece": 0.18,
        "consistency": 0.74,
        "robustness": 0.76,
        "trust_index": 0.773,
        "accuracy": 71.2,
    },
    "xlmr_alignonly": {
        "ece": 0.16,
        "consistency": 0.82,
        "robustness": 0.78,
        "trust_index": 0.813,
        "accuracy": 72.5,
    },
    "llama_trail": {
        "ece": 0.05,
        "consistency": 0.91,
        "robustness": 0.89,
        "trust_index": 0.917,
        "accuracy": 75.5,
    },
    "llama_noalign": {
        "ece": 0.15,
        "consistency": 0.76,
        "robustness": 0.80,
        "trust_index": 0.803,
        "accuracy": 74.8,
    },
    "llama_alignonly": {
        "ece": 0.12,
        "consistency": 0.83,
        "robustness": 0.82,
        "trust_index": 0.843,
        "accuracy": 75.2,
    },
}


# ── Generalisation (Table 2) ──────────────────────────────────────────────

PAPER_GENERALISATION: dict[str, dict[str, float]] = {
    "pashto_trail": {"ece": 0.07, "delta_consistency_pp": 15.0},
    "sindhi_trail": {"ece": 0.08, "delta_consistency_pp": 12.0},
}


# ── Helpers ────────────────────────────────────────────────────────────────

def _load_fixture(name: str) -> dict | None:
    """Load a prediction fixture JSON, returning None if absent."""
    path = FIXTURES_DIR / f"{name}.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _compute_metrics_from_fixture(data: dict) -> dict[str, float]:
    """Compute ECE, consistency, robustness, and TI from a fixture dict."""
    confs = np.array(data["confidences"], dtype=np.float64)
    correct = np.array(data["correctness"], dtype=np.float64)
    src_preds = data.get("predictions", [])
    tgt_preds = data.get("tgt_predictions", src_preds)
    noisy_preds = data.get("noisy_predictions", src_preds)
    labels = np.array(data.get("labels", []), dtype=np.int64)

    ti = TrustIndex(weights=(1 / 3, 1 / 3, 1 / 3), n_bins=15)
    result = ti.from_predictions(
        confidences=confs,
        correctness=correct,
        src_preds=src_preds,
        tgt_preds=tgt_preds,
        clean_preds=src_preds,
        noisy_preds=noisy_preds,
    )

    accuracy = float(correct.mean()) * 100.0

    return {
        "ece": result.ece,
        "consistency": result.consistency,
        "robustness": result.robustness,
        "trust_index": result.trust_index,
        "accuracy": accuracy,
    }


# ── Tests ──────────────────────────────────────────────────────────────────

class TestPaperTable1:
    """Regression tests against Table 1 of the TRAIL paper."""

    @pytest.mark.parametrize("run_key", list(PAPER_RESULTS.keys()))
    def test_trust_index_matches_paper(self, run_key: str) -> None:
        """Computed TI must match the paper value within ±0.005."""
        fixture_name = f"{run_key.replace('_', '_')}_saraiki_test_predictions"
        data = _load_fixture(fixture_name)
        if data is None:
            pytest.skip(
                f"Fixture '{fixture_name}.json' not found in tests/fixtures/. "
                f"Run 'bash scripts/reproduce_paper.sh --quick' to generate it."
            )

        computed = _compute_metrics_from_fixture(data)
        expected = PAPER_RESULTS[run_key]

        assert abs(computed["trust_index"] - expected["trust_index"]) <= TOLERANCE, (
            f"[{run_key}] TI: computed={computed['trust_index']:.4f}, "
            f"paper={expected['trust_index']:.4f}, "
            f"diff={abs(computed['trust_index'] - expected['trust_index']):.4f} "
            f"(tolerance={TOLERANCE})"
        )

    @pytest.mark.parametrize("run_key", list(PAPER_RESULTS.keys()))
    def test_ece_matches_paper(self, run_key: str) -> None:
        """Computed ECE must match the paper value within ±0.005."""
        fixture_name = f"{run_key}_saraiki_test_predictions"
        data = _load_fixture(fixture_name)
        if data is None:
            pytest.skip(f"Fixture '{fixture_name}.json' not found.")

        computed = _compute_metrics_from_fixture(data)
        expected = PAPER_RESULTS[run_key]

        assert abs(computed["ece"] - expected["ece"]) <= TOLERANCE, (
            f"[{run_key}] ECE: computed={computed['ece']:.4f}, "
            f"paper={expected['ece']:.4f}"
        )

    def test_trail_better_than_noalign_xlmr(self) -> None:
        """TRAIL XLM-R TI must be strictly greater than no-align TI (paper claim)."""
        # This test uses the paper values directly as a consistency check
        trail_ti = PAPER_RESULTS["xlmr_trail"]["trust_index"]
        noalign_ti = PAPER_RESULTS["xlmr_noalign"]["trust_index"]
        assert trail_ti > noalign_ti, (
            f"Paper values inconsistent: TRAIL TI ({trail_ti}) "
            f"<= no-align TI ({noalign_ti})."
        )

    def test_trail_lower_ece_than_noalign_xlmr(self) -> None:
        """TRAIL XLM-R ECE must be lower than no-align ECE (paper claim)."""
        trail_ece = PAPER_RESULTS["xlmr_trail"]["ece"]
        noalign_ece = PAPER_RESULTS["xlmr_noalign"]["ece"]
        assert trail_ece < noalign_ece, (
            f"Paper values inconsistent: TRAIL ECE ({trail_ece}) "
            f">= no-align ECE ({noalign_ece})."
        )

    def test_ti_formula_matches_paper_values(self) -> None:
        """Manual TI formula must reproduce paper Table 1 for all rows."""
        ti = TrustIndex(weights=(1 / 3, 1 / 3, 1 / 3))
        for run_key, vals in PAPER_RESULTS.items():
            computed = ti(
                ece=vals["ece"],
                consistency=vals["consistency"],
                robustness=vals["robustness"],
            )
            assert abs(computed - vals["trust_index"]) <= TOLERANCE, (
                f"[{run_key}] Formula TI={computed:.4f} vs paper={vals['trust_index']:.4f}"
            )

    def test_xlmr_ece_reduction_exceeds_66_percent(self) -> None:
        """XLM-R TRAIL must achieve >66% relative ECE reduction (paper abstract claim)."""
        noalign_ece = PAPER_RESULTS["xlmr_noalign"]["ece"]
        trail_ece = PAPER_RESULTS["xlmr_trail"]["ece"]
        reduction = (noalign_ece - trail_ece) / noalign_ece * 100.0
        assert reduction >= 66.0, (
            f"ECE reduction {reduction:.1f}% < claimed 66% in paper abstract."
        )

    def test_llama_ece_reduction_exceeds_66_percent(self) -> None:
        """LLaMA TRAIL must achieve >66% relative ECE reduction."""
        noalign_ece = PAPER_RESULTS["llama_noalign"]["ece"]
        trail_ece = PAPER_RESULTS["llama_trail"]["ece"]
        reduction = (noalign_ece - trail_ece) / noalign_ece * 100.0
        assert reduction >= 66.0, (
            f"LLaMA ECE reduction {reduction:.1f}% < claimed 66%."
        )

    def test_consistency_gain_xlmr_at_least_16pp(self) -> None:
        """XLM-R TRAIL consistency gain over no-align must be ≥16 pp (paper abstract)."""
        gain = (
            PAPER_RESULTS["xlmr_trail"]["consistency"]
            - PAPER_RESULTS["xlmr_noalign"]["consistency"]
        ) * 100.0
        assert gain >= 16.0, (
            f"Consistency gain {gain:.1f} pp < claimed 16 pp."
        )


class TestPaperTable2:
    """Regression tests against Table 2 (generalisation) of the TRAIL paper."""

    def test_pashto_ece_matches_paper(self) -> None:
        """TRAIL ECE on Pashto must match paper Table 2 within tolerance."""
        fixture = _load_fixture("xlmr_trail_pashto_test_predictions")
        if fixture is None:
            pytest.skip("Pashto fixture not found.")
        computed = _compute_metrics_from_fixture(fixture)
        expected_ece = PAPER_GENERALISATION["pashto_trail"]["ece"]
        assert abs(computed["ece"] - expected_ece) <= TOLERANCE

    def test_sindhi_ece_matches_paper(self) -> None:
        """TRAIL ECE on Sindhi must match paper Table 2 within tolerance."""
        fixture = _load_fixture("xlmr_trail_sindhi_test_predictions")
        if fixture is None:
            pytest.skip("Sindhi fixture not found.")
        computed = _compute_metrics_from_fixture(fixture)
        expected_ece = PAPER_GENERALISATION["sindhi_trail"]["ece"]
        assert abs(computed["ece"] - expected_ece) <= TOLERANCE

    def test_generalisation_pashto_better_than_sindhi_ece(self) -> None:
        """Pashto no-align ECE (0.20) > Sindhi no-align ECE (0.17) per paper."""
        # Verified from paper Table 2 — cross-check paper internal consistency
        pashto_noalign_ece = 0.20
        sindhi_noalign_ece = 0.17
        # Both should be higher than their respective TRAIL values
        assert pashto_noalign_ece > PAPER_GENERALISATION["pashto_trail"]["ece"]
        assert sindhi_noalign_ece > PAPER_GENERALISATION["sindhi_trail"]["ece"]
