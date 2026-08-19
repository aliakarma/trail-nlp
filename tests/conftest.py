"""Shared pytest fixtures for the TRAIL test suite.

All fixtures marked ``scope='session'`` are constructed once per test
session and reused. GPU-requiring tests are marked ``@pytest.mark.gpu``
and are skipped automatically when no CUDA device is available.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch import Tensor

# ── Constants ──────────────────────────────────────────────────────────────
FIXTURES_DIR = Path(__file__).parent / "fixtures"
BATCH_SIZE = 8
SEQ_LEN = 32
HIDDEN_DIM = 64
NUM_CLASSES = 3
VOCAB_SIZE = 1000

# ── Tiny model for fast CPU tests ──────────────────────────────────────────


class TinyClassifier(nn.Module):
    """Minimal 2-layer encoder + linear head for unit/integration tests.

    Avoids downloading any HuggingFace checkpoint; runs on CPU in <1 s.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        hidden_dim: int = HIDDEN_DIM,
        num_labels: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=128,
                dropout=0.0,
                batch_first=True,
            ),
            num_layers=2,
        )
        self.classifier = nn.Linear(hidden_dim, num_labels)
        self.hidden_dim = hidden_dim
        self.num_labels = num_labels

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        """Forward pass: embed → encode → CLS-pool → classify.

        Args:
            input_ids:      ``(N, L)`` token IDs.
            attention_mask: ``(N, L)`` binary mask.

        Returns:
            ``(N, K)`` logits.
        """
        x = self.embedding(input_ids)               # (N, L, d)
        # Transformer expects src_key_padding_mask: True = pad token
        pad_mask = (attention_mask == 0)
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        cls_repr = x[:, 0, :]                       # CLS token (N, d)
        return self.classifier(cls_repr)             # (N, K)

    def get_representation(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        layer_idx: int = -1,
    ) -> Tensor:
        """Return CLS representation (used by alignment loss in tests)."""
        x = self.embedding(input_ids)
        pad_mask = (attention_mask == 0)
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        return x[:, 0, :]


# ── Session-scoped fixtures ────────────────────────────────────────────────


@pytest.fixture(scope="session")
def tiny_model() -> TinyClassifier:
    """A tiny CPU-runnable classifier for fast unit and integration tests."""
    model = TinyClassifier(
        vocab_size=VOCAB_SIZE,
        hidden_dim=HIDDEN_DIM,
        num_labels=NUM_CLASSES,
    )
    model.eval()
    return model


@pytest.fixture(scope="session")
def tiny_batch() -> dict[str, Tensor]:
    """A batch of 8 synthetic examples with correct shapes and types.

    Returns a dictionary matching the :class:`~trail.data.TrailCollator`
    output format.
    """
    torch.manual_seed(0)
    input_ids = torch.randint(1, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))
    attention_mask = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
    # Simulate padding in last 4 tokens of each sequence
    attention_mask[:, -4:] = 0
    labels = torch.randint(0, NUM_CLASSES, (BATCH_SIZE,))
    par_ids = torch.randint(1, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))
    par_mask = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "parallel_en_input_ids": par_ids,
        "parallel_en_attention_mask": par_mask,
        "noisy_input_ids": torch.randint(1, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN)),
        "noisy_attention_mask": torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long),
    }


@pytest.fixture(scope="session")
def random_logits_labels() -> tuple[Tensor, Tensor]:
    """Random logits and labels for loss unit tests.

    Returns:
        Tuple ``(logits, labels)`` where logits is ``(32, 3)`` and
        labels is ``(32,)``.
    """
    torch.manual_seed(1)
    logits = torch.randn(32, NUM_CLASSES)
    labels = torch.randint(0, NUM_CLASSES, (32,))
    return logits, labels


@pytest.fixture(scope="session")
def perfect_calibration_inputs() -> tuple[Tensor, Tensor]:
    """Logits and labels engineered for near-perfect calibration.

    Constructs a scenario where the max confidence equals the actual
    accuracy in every confidence bin, so ECE ≈ 0 and MMCE ≈ 0.

    Returns:
        Tuple ``(logits, labels)`` — both ``(100,)`` effective.
    """
    torch.manual_seed(2)
    n = 200
    # Build predictions where confidence = accuracy by construction:
    # group examples into 5 bands of 40, confidence ~= accuracy in each band
    confs = torch.tensor(
        [0.6] * 40 + [0.7] * 40 + [0.8] * 40 + [0.9] * 40 + [0.95] * 40,
        dtype=torch.float32,
    )
    correct_flags = torch.zeros(n, dtype=torch.long)
    correct_flags[:24] = 1    # 24/40 = 0.60 correct in first band
    correct_flags[40:68] = 1  # 28/40 = 0.70 correct in second band
    correct_flags[80:112] = 1 # 32/40 = 0.80 correct in third band
    correct_flags[120:156] = 1# 36/40 = 0.90 correct in fourth band
    correct_flags[160:198] = 1# 38/40 = 0.95 correct in fifth band

    # Convert to logits: confidence of predicted class (class 0) matches P exactly
    logits = torch.zeros(n, NUM_CLASSES)
    for i in range(n):
        P = confs[i]
        logits[i, 0] = torch.log(P)
        logits[i, 1] = torch.log((1.0 - P) / 2.0)
        logits[i, 2] = torch.log((1.0 - P) / 2.0)
    labels = 1 - correct_flags   # label 0 (correct prediction) when correct_flags=1

    return logits, labels


@pytest.fixture(scope="session")
def overconfident_inputs() -> tuple[Tensor, Tensor]:
    """Logits and labels for an overconfident model (≈50% accuracy, >90% conf).

    Returns:
        Tuple ``(logits, labels)``.
    """
    torch.manual_seed(3)
    n = 100
    # Model always predicts class 0 with high confidence
    logits = torch.zeros(n, NUM_CLASSES)
    logits[:, 0] = 5.0   # confidence ≈ 0.993 after softmax
    logits[:, 1] = -2.0
    logits[:, 2] = -2.0
    # But only 50% of labels are actually class 0
    labels = torch.zeros(n, dtype=torch.long)
    labels[n // 2 :] = 1
    return logits, labels


@pytest.fixture(scope="session")
def sst2_logits() -> np.ndarray:
    """Pre-saved logits from a reference BERT model fine-tuned on SST-2.

    Used to verify that the ECE implementation matches the published value
    (≈0.04) from Guo et al. (2017), ICML.

    Returns:
        ``(N, 2)`` float32 logits array loaded from ``tests/fixtures/``.
    """
    path = FIXTURES_DIR / "sst2_bert_logits.npy"
    if not path.exists():
        pytest.skip(f"SST-2 logits fixture not found: {path}")
    return np.load(str(path)).astype(np.float32)


@pytest.fixture(scope="session")
def sst2_labels() -> np.ndarray:
    """Pre-saved labels for the SST-2 validation set.

    Returns:
        ``(N,)`` int64 label array.
    """
    path = FIXTURES_DIR / "sst2_bert_labels.npy"
    if not path.exists():
        pytest.skip(f"SST-2 labels fixture not found: {path}")
    return np.load(str(path)).astype(np.int64)


@pytest.fixture(scope="session")
def paper_prediction_fixtures() -> dict[str, Any]:
    """Load saved prediction files for regression tests.

    Returns a dictionary keyed by run identifier, each containing
    ``confidences``, ``correctness``, and ``predictions`` arrays.
    """
    results: dict[str, Any] = {}
    for name in [
        "xlmr_trail_saraiki_test_predictions",
        "xlmr_noalign_saraiki_test_predictions",
        "llama_trail_saraiki_test_predictions",
    ]:
        path = FIXTURES_DIR / f"{name}.json"
        if path.exists():
            with path.open() as fh:
                raw = json.load(fh)
            results[name] = {
                "confidences": np.array(raw["confidences"], dtype=np.float64),
                "correctness": np.array(raw["correctness"], dtype=np.float64),
                "predictions": np.array(raw["predictions"], dtype=np.int64),
            }
    return results


# ── Parametrised helpers ───────────────────────────────────────────────────


@pytest.fixture(params=[8, 16, 32])
def batch_size(request: pytest.FixtureRequest) -> int:
    """Parametrised batch size for batch-invariance tests."""
    return int(request.param)


@pytest.fixture(params=["laplace", "rbf"])
def mmce_kernel(request: pytest.FixtureRequest) -> str:
    """Parametrised MMCE kernel type."""
    return str(request.param)
