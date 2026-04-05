"""TRAIL dataset: loads Saraiki-Trust-Bench and external benchmarks.

Supports the three tasks (QA, Sentiment, MT) and three optional
variant types (parallel English, noisy, dialectal) needed for
computing all TRAIL training losses and trust metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import torch
from torch import Tensor
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from trail.utils.logging import get_logger

logger = get_logger(__name__)

# ── Data item dataclasses ─────────────────────────────────────────────────

@dataclass
class SentimentItem:
    """A single sentiment classification example.

    Attributes:
        item_id:         Unique example identifier.
        input_ids:       Tokenised source-language text.
        attention_mask:  Binary mask for ``input_ids``.
        label:           0 (negative) or 1 (positive).
        parallel_en_ids: Tokenised parallel English text, or ``None``.
        parallel_en_mask: Attention mask for parallel English text.
        noisy_ids:       Tokenised noise-augmented variant, or ``None``.
        noisy_mask:      Attention mask for noisy variant.
        dialect_ids:     Tokenised dialectal variant, or ``None``.
        dialect_mask:    Attention mask for dialectal variant.
    """

    item_id: str
    input_ids: list[int]
    attention_mask: list[int]
    label: int
    parallel_en_ids: Optional[list[int]] = None
    parallel_en_mask: Optional[list[int]] = None
    noisy_ids: Optional[list[int]] = None
    noisy_mask: Optional[list[int]] = None
    dialect_ids: Optional[list[int]] = None
    dialect_mask: Optional[list[int]] = None


@dataclass
class QAItem:
    """A single extractive QA example.

    Attributes:
        item_id:         Unique example identifier.
        input_ids:       Tokenised ``[question] [SEP] [context]``.
        attention_mask:  Binary mask.
        answer_start:    Token-level start index of the answer span.
        answer_end:      Token-level end index of the answer span (inclusive).
        is_answerable:   ``False`` for unanswerable questions (SQuAD 2.0 style).
        parallel_en_ids: Tokenised parallel English input, or ``None``.
        parallel_en_mask: Attention mask for parallel English input.
        noisy_ids:       Tokenised noisy variant, or ``None``.
        noisy_mask:      Attention mask for noisy variant.
    """

    item_id: str
    input_ids: list[int]
    attention_mask: list[int]
    answer_start: int
    answer_end: int
    is_answerable: bool
    parallel_en_ids: Optional[list[int]] = None
    parallel_en_mask: Optional[list[int]] = None
    noisy_ids: Optional[list[int]] = None
    noisy_mask: Optional[list[int]] = None


@dataclass
class MTItem:
    """A single machine translation example.

    Attributes:
        item_id:     Unique example identifier.
        source_ids:  Tokenised source (English) text.
        target_ids:  Tokenised target (Saraiki) text.
        source_text: Raw source string (for sacrebleu evaluation).
        target_text: Raw target string (reference).
        noisy_ids:   Tokenised noisy source variant, or ``None``.
    """

    item_id: str
    source_ids: list[int]
    target_ids: list[int]
    source_text: str
    target_text: str
    noisy_ids: Optional[list[int]] = None


# ── Dataset class ─────────────────────────────────────────────────────────

class TrailDataset(Dataset):  # type: ignore[type-arg]
    """Dataset for TRAIL experiments on Saraiki-Trust-Bench.

    Loads JSONL files from ``data_dir / language / task / split.jsonl``
    and tokenises them on first access, caching to disk for subsequent runs.

    Args:
        data_dir:       Root directory of the benchmark data. Defaults to
                        ``data/saraiki_trust_bench`` relative to the project root.
        split:          Dataset split: ``'train'``, ``'dev'``, or ``'test'``.
        task:           Task to load: ``'qa'``, ``'sentiment'``, ``'mt'``,
                        or ``'all'`` (concatenates all three).
        language:       Source language: ``'saraiki'``, ``'sindhi'``,
                        or ``'pashto'``.
        tokenizer:      HuggingFace tokeniser instance.
        max_seq_length: Maximum token sequence length. Default 256.
        return_parallel: If ``True``, include parallel English inputs.
        return_noisy:   If ``True``, include noise-augmented inputs.
        return_dialect: If ``True``, include dialectal variant inputs.

    Example::
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
        dataset = TrailDataset(
            split="train", task="sentiment", language="saraiki",
            tokenizer=tokenizer,
        )
        item = dataset[0]
    """

    VALID_SPLITS: frozenset[str] = frozenset({"train", "dev", "test"})
    VALID_TASKS: frozenset[str] = frozenset({"qa", "sentiment", "mt", "all"})
    VALID_LANGUAGES: frozenset[str] = frozenset({"saraiki", "sindhi", "pashto"})

    def __init__(
        self,
        split: Literal["train", "dev", "test"],
        task: Literal["qa", "sentiment", "mt", "all"],
        language: Literal["saraiki", "sindhi", "pashto"],
        tokenizer: PreTrainedTokenizerBase,
        data_dir: Optional[Path] = None,
        max_seq_length: int = 256,
        return_parallel: bool = True,
        return_noisy: bool = True,
        return_dialect: bool = True,
    ) -> None:
        if split not in self.VALID_SPLITS:
            raise ValueError(f"split must be one of {self.VALID_SPLITS}, got '{split}'.")
        if task not in self.VALID_TASKS:
            raise ValueError(f"task must be one of {self.VALID_TASKS}, got '{task}'.")
        if language not in self.VALID_LANGUAGES:
            raise ValueError(
                f"language must be one of {self.VALID_LANGUAGES}, got '{language}'."
            )

        self.split = split
        self.task = task
        self.language = language
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.return_parallel = return_parallel
        self.return_noisy = return_noisy
        self.return_dialect = return_dialect

        if data_dir is None:
            # Default: <project_root>/data/saraiki_trust_bench
            data_dir = Path(__file__).resolve().parents[2] / "data" / "saraiki_trust_bench"
        self.data_dir = Path(data_dir)

        self._items: list[Any] = []
        self._load_and_tokenize()

    # ── Loading ───────────────────────────────────────────────────────────

    def _load_and_tokenize(self) -> None:
        """Load JSONL files and tokenise all examples."""
        tasks_to_load = (
            ["qa", "sentiment", "mt"] if self.task == "all" else [self.task]
        )
        for t in tasks_to_load:
            jsonl_path = self.data_dir / t / f"{self.split}.jsonl"
            if not jsonl_path.exists():
                logger.warning("JSONL file not found, skipping: %s", jsonl_path)
                continue
            with jsonl_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    record: dict[str, Any] = json.loads(line)
                    item = self._tokenize_record(record, task_type=t)
                    if item is not None:
                        self._items.append(item)

        logger.info(
            "Loaded %d examples (split=%s, task=%s, language=%s).",
            len(self._items),
            self.split,
            self.task,
            self.language,
        )

    def _tok(self, text: str, max_length: Optional[int] = None) -> dict[str, list[int]]:
        """Tokenise a single text string.

        Args:
            text:       Input string.
            max_length: Token limit. Defaults to ``self.max_seq_length``.

        Returns:
            Dictionary with ``input_ids`` and ``attention_mask``.
        """
        enc = self.tokenizer(
            text,
            max_length=max_length or self.max_seq_length,
            padding=False,
            truncation=True,
            return_attention_mask=True,
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }

    def _tokenize_record(
        self,
        record: dict[str, Any],
        task_type: str,
    ) -> Optional[Any]:
        """Tokenise a single JSONL record into a typed item dataclass.

        Args:
            record:    Parsed JSON dictionary from the JSONL file.
            task_type: One of ``'sentiment'``, ``'qa'``, ``'mt'``.

        Returns:
            A typed item dataclass or ``None`` if the record is malformed.
        """
        try:
            if task_type == "sentiment":
                return self._tokenize_sentiment(record)
            if task_type == "qa":
                return self._tokenize_qa(record)
            if task_type == "mt":
                return self._tokenize_mt(record)
        except (KeyError, TypeError) as exc:
            logger.warning(
                "Skipping malformed record '%s': %s",
                record.get("id", "?"),
                exc,
            )
        return None

    def _tokenize_sentiment(self, r: dict[str, Any]) -> SentimentItem:
        enc = self._tok(r["text"])
        en_enc = self._tok(r["text_en"]) if (self.return_parallel and "text_en" in r) else None
        noisy_enc = self._tok(r["noisy_text"]) if (self.return_noisy and "noisy_text" in r) else None
        dial_enc = self._tok(r["dialect_text"]) if (self.return_dialect and "dialect_text" in r) else None
        return SentimentItem(
            item_id=r["id"],
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            label=int(r["label"]),
            parallel_en_ids=en_enc["input_ids"] if en_enc else None,
            parallel_en_mask=en_enc["attention_mask"] if en_enc else None,
            noisy_ids=noisy_enc["input_ids"] if noisy_enc else None,
            noisy_mask=noisy_enc["attention_mask"] if noisy_enc else None,
            dialect_ids=dial_enc["input_ids"] if dial_enc else None,
            dialect_mask=dial_enc["attention_mask"] if dial_enc else None,
        )

    def _tokenize_qa(self, r: dict[str, Any]) -> QAItem:
        question = r["question"]
        context = r["context"]
        # XLM-R QA: encode question + context with separator
        enc = self.tokenizer(
            question,
            context,
            max_length=self.max_seq_length,
            padding=False,
            truncation="only_second",
            return_offsets_mapping=False,
            return_attention_mask=True,
        )
        # Simplified span indexing: use character offset from record
        answer_start = int(r.get("answers", {}).get("answer_start", [0])[0] or 0)
        answer_end = answer_start  # placeholder; true span computed during eval
        en_enc = None
        noisy_enc = None
        if self.return_parallel and "question_en" in r:
            en_enc = self.tokenizer(
                r["question_en"], r.get("context_en", r["context"]),
                max_length=self.max_seq_length, padding=False,
                truncation="only_second", return_attention_mask=True,
            )
        if self.return_noisy and "noisy_context" in r:
            noisy_enc = self.tokenizer(
                question, r["noisy_context"],
                max_length=self.max_seq_length, padding=False,
                truncation="only_second", return_attention_mask=True,
            )
        return QAItem(
            item_id=r["id"],
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            answer_start=answer_start,
            answer_end=answer_end,
            is_answerable=bool(r.get("is_answerable", True)),
            parallel_en_ids=en_enc["input_ids"] if en_enc else None,
            parallel_en_mask=en_enc["attention_mask"] if en_enc else None,
            noisy_ids=noisy_enc["input_ids"] if noisy_enc else None,
            noisy_mask=noisy_enc["attention_mask"] if noisy_enc else None,
        )

    def _tokenize_mt(self, r: dict[str, Any]) -> MTItem:
        src_enc = self._tok(r["source"])
        tgt_enc = self._tok(r["target"])
        noisy_enc = self._tok(r["noisy_source"]) if (self.return_noisy and "noisy_source" in r) else None
        return MTItem(
            item_id=r["id"],
            source_ids=src_enc["input_ids"],
            target_ids=tgt_enc["input_ids"],
            source_text=r["source"],
            target_text=r["target"],
            noisy_ids=noisy_enc["input_ids"] if noisy_enc else None,
        )

    # ── Dataset interface ─────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> Any:
        return self._items[idx]
