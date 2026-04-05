"""Unit tests for data loading, collation, and noise augmentation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import torch

from trail.data.collator import TrailCollator
from trail.data.dataset import SentimentItem, TrailDataset
from trail.data.noise_augment import CharacterNoisePipeline


# ── Helpers ────────────────────────────────────────────────────────────────

class _MockTokenizer:
    """Minimal tokeniser mock sufficient for TrailDataset tests."""

    pad_token: str = "[PAD]"
    pad_token_id: int = 0
    eos_token: str = "[EOS]"

    def __call__(
        self,
        text: object,
        *args: object,
        **kwargs: object,
    ) -> dict:
        # Returns fixed-length encoding regardless of text content
        ids = [1, 2, 3, 4, 5]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _write_sentiment_jsonl(path: Path, n: int = 10) -> None:
    """Write n synthetic sentiment examples to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n):
            rec = {
                "id": f"sent_train_{i:04d}",
                "text": f"سرائیکی جملہ نمبر {i}",
                "label": i % 2,
                "text_en": f"English sentence number {i}",
                "noisy_text": f"سرائیکی جملہ نمبر {i} noisy",
                "dialect_text": f"سرائیکی جملہ دیالیکٹ {i}",
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ── CharacterNoisePipeline ─────────────────────────────────────────────────


class TestCharacterNoisePipeline:
    """Tests for :class:`~trail.data.noise_augment.CharacterNoisePipeline`."""

    def test_output_is_string(self) -> None:
        """Pipeline must return a string for any string input."""
        pipeline = CharacterNoisePipeline(p_per_char=0.05, seed=0)
        result = pipeline("سرائیکی")
        assert isinstance(result, str)

    def test_empty_string_unchanged(self) -> None:
        """Empty input must be returned unchanged."""
        pipeline = CharacterNoisePipeline(p_per_char=0.5, seed=0)
        assert pipeline("") == ""

    def test_zero_probability_unchanged(self) -> None:
        """p_per_char=0.0 must leave the text unchanged."""
        pipeline = CharacterNoisePipeline(p_per_char=0.0, seed=0)
        text = "سرائیکی متن"
        assert pipeline(text) == text

    def test_high_probability_changes_text(self) -> None:
        """p_per_char=1.0 must produce a different string for non-trivial input."""
        pipeline = CharacterNoisePipeline(p_per_char=1.0, seed=0)
        text = "ABCDEFGHIJ"
        # With p=1, virtually every character should be perturbed
        noisy = pipeline(text)
        # At least some characters should differ
        n_changed = sum(a != b for a, b in zip(text, noisy[:len(text)]))
        # Also allow length changes from insertions
        changed = noisy != text
        assert changed or n_changed > 0 or len(noisy) != len(text)

    def test_reproducibility_with_seed(self) -> None:
        """Same seed must produce identical output."""
        text = "سرائیکی متن"
        p1 = CharacterNoisePipeline(p_per_char=0.3, seed=42)
        p2 = CharacterNoisePipeline(p_per_char=0.3, seed=42)
        assert p1(text) == p2(text)

    def test_invalid_probability_raises(self) -> None:
        """p_per_char outside [0, 1] must raise ValueError."""
        with pytest.raises(ValueError, match="\\[0, 1\\]"):
            CharacterNoisePipeline(p_per_char=1.5)

    def test_invalid_ocr_path_raises(self) -> None:
        """Non-existent OCR confusion table path must raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            CharacterNoisePipeline(ocr_confusion_path=Path("/no/such/file.json"))

    def test_custom_ocr_table_loaded(self) -> None:
        """A valid custom OCR confusion table JSON must be loaded without error."""
        with tempfile.NamedTemporaryFile(
            suffix=".json", mode="w", encoding="utf-8", delete=False
        ) as f:
            json.dump({"\u0627": ["\u0622"]}, f)
            tmp_path = Path(f.name)
        try:
            pipeline = CharacterNoisePipeline(
                p_per_char=0.5, ocr_confusion_path=tmp_path, seed=0
            )
            result = pipeline("\u0627\u0628\u062a")
            assert isinstance(result, str)
        finally:
            tmp_path.unlink()

    def test_arabic_script_safety(self) -> None:
        """Noise pipeline must not raise on Arabic-script Saraiki text."""
        pipeline = CharacterNoisePipeline(p_per_char=0.2, seed=7)
        text = "ساڈا سرائیکی سوہنا اے"
        result = pipeline(text)
        assert isinstance(result, str) and len(result) > 0


# ── TrailDataset ──────────────────────────────────────────────────────────


class TestTrailDataset:
    """Tests for :class:`~trail.data.dataset.TrailDataset`."""

    def test_loads_sentiment_from_jsonl(self) -> None:
        """Dataset must load correct number of examples from JSONL file."""
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            _write_sentiment_jsonl(data_dir / "sentiment" / "train.jsonl", n=10)
            tokenizer = _MockTokenizer()
            ds = TrailDataset(
                split="train",
                task="sentiment",
                language="saraiki",
                tokenizer=tokenizer,  # type: ignore[arg-type]
                data_dir=data_dir,
            )
        assert len(ds) == 10

    def test_item_is_sentiment_item(self) -> None:
        """Each item must be a SentimentItem dataclass."""
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            _write_sentiment_jsonl(data_dir / "sentiment" / "train.jsonl", n=5)
            tokenizer = _MockTokenizer()
            ds = TrailDataset(
                split="train", task="sentiment", language="saraiki",
                tokenizer=tokenizer, data_dir=data_dir,  # type: ignore[arg-type]
            )
        assert isinstance(ds[0], SentimentItem)

    def test_missing_jsonl_logs_warning_not_raises(self, caplog: pytest.LogCaptureFixture) -> None:
        """Missing JSONL file must log a warning, not raise an exception."""
        import logging
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer = _MockTokenizer()
            with caplog.at_level(logging.WARNING):
                ds = TrailDataset(
                    split="train", task="sentiment", language="saraiki",
                    tokenizer=tokenizer, data_dir=Path(tmp),  # type: ignore[arg-type]
                )
        assert len(ds) == 0

    def test_invalid_split_raises(self) -> None:
        """Unknown split must raise ValueError."""
        with pytest.raises(ValueError, match="split must be one of"):
            TrailDataset(
                split="invalid",  # type: ignore[arg-type]
                task="sentiment",
                language="saraiki",
                tokenizer=_MockTokenizer(),  # type: ignore[arg-type]
            )

    def test_invalid_task_raises(self) -> None:
        """Unknown task must raise ValueError."""
        with pytest.raises(ValueError, match="task must be one of"):
            TrailDataset(
                split="train",
                task="unknown",  # type: ignore[arg-type]
                language="saraiki",
                tokenizer=_MockTokenizer(),  # type: ignore[arg-type]
            )

    def test_invalid_language_raises(self) -> None:
        """Unknown language must raise ValueError."""
        with pytest.raises(ValueError, match="language must be one of"):
            TrailDataset(
                split="train",
                task="sentiment",
                language="klingon",  # type: ignore[arg-type]
                tokenizer=_MockTokenizer(),  # type: ignore[arg-type]
            )

    def test_label_values_are_zero_or_one(self) -> None:
        """All sentiment labels must be 0 or 1."""
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            _write_sentiment_jsonl(data_dir / "sentiment" / "train.jsonl", n=20)
            tokenizer = _MockTokenizer()
            ds = TrailDataset(
                split="train", task="sentiment", language="saraiki",
                tokenizer=tokenizer, data_dir=data_dir,  # type: ignore[arg-type]
            )
        for item in ds:
            assert item.label in (0, 1), f"Unexpected label: {item.label}"


# ── TrailCollator ─────────────────────────────────────────────────────────


class TestTrailCollator:
    """Tests for :class:`~trail.data.collator.TrailCollator`."""

    def _make_sentiment_batch(self, n: int = 4) -> list[SentimentItem]:
        """Create a list of synthetic SentimentItems."""
        return [
            SentimentItem(
                item_id=f"test_{i}",
                input_ids=[1, 2, 3, i + 1],
                attention_mask=[1, 1, 1, 1],
                label=i % 2,
                parallel_en_ids=[4, 5, 6, i + 1],
                parallel_en_mask=[1, 1, 1, 1],
                noisy_ids=[7, 8, 9, i + 1],
                noisy_mask=[1, 1, 1, 1],
            )
            for i in range(n)
        ]

    def test_collator_returns_dict(self) -> None:
        """Collator must return a dictionary."""
        collator = TrailCollator(
            tokenizer=_MockTokenizer(),  # type: ignore[arg-type]
        )
        batch = self._make_sentiment_batch(4)
        result = collator(batch)
        assert isinstance(result, dict)

    def test_collator_has_required_keys(self) -> None:
        """Output dict must contain all required tensor keys."""
        collator = TrailCollator(tokenizer=_MockTokenizer())  # type: ignore[arg-type]
        batch = self._make_sentiment_batch(4)
        result = collator(batch)
        for key in ("input_ids", "attention_mask", "labels"):
            assert key in result, f"Key '{key}' missing from collated batch."

    def test_collator_input_ids_shape(self) -> None:
        """input_ids must have shape (batch_size, max_seq_len)."""
        collator = TrailCollator(tokenizer=_MockTokenizer())  # type: ignore[arg-type]
        batch = self._make_sentiment_batch(4)
        result = collator(batch)
        assert result["input_ids"].shape[0] == 4
        assert result["input_ids"].ndim == 2

    def test_collator_labels_shape(self) -> None:
        """labels must have shape (batch_size,)."""
        collator = TrailCollator(tokenizer=_MockTokenizer())  # type: ignore[arg-type]
        batch = self._make_sentiment_batch(4)
        result = collator(batch)
        assert result["labels"].shape == (4,)

    def test_collator_unsupported_type_raises(self) -> None:
        """Passing an unknown item type must raise TypeError."""
        collator = TrailCollator(tokenizer=_MockTokenizer())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Unsupported batch item type"):
            collator([{"key": "val"}, {"key": "val"}])  # type: ignore[arg-type]
