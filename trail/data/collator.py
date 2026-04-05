"""Batch collation for TRAIL training.

Pads variable-length sequences within a batch and assembles the
``TrailBatch`` TypedDict consumed by the training loop.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizerBase

from trail.data.dataset import MTItem, QAItem, SentimentItem


def _pad_ids(
    sequences: list[Optional[list[int]]],
    pad_value: int = 0,
) -> Optional[Tensor]:
    """Pad a list of optional token-ID sequences into a 2-D tensor.

    Args:
        sequences:  List of token-ID lists or ``None`` values.
        pad_value:  Padding token ID. Default 0.

    Returns:
        ``(N, L)`` padded tensor, or ``None`` if all sequences are ``None``.
    """
    valid = [s for s in sequences if s is not None]
    if len(valid) == 0:
        return None
    tensors = [torch.tensor(s, dtype=torch.long) for s in valid]
    return pad_sequence(tensors, batch_first=True, padding_value=pad_value)


class TrailCollator:
    """Collation callable for :class:`~trail.data.TrailDataset`.

    Pads all sequences in a batch to the same length, creates attention
    masks, and returns a flat dictionary consumed by the training loop.

    Args:
        tokenizer:   HuggingFace tokeniser (used for ``pad_token_id``).
        max_length:  Hard cap on sequence length after padding.

    Example::
        collator = TrailCollator(tokenizer)
        loader = DataLoader(dataset, batch_size=16, collate_fn=collator)
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 256,
    ) -> None:
        self.pad_id: int = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else 0
        )
        self.max_length = max_length

    def __call__(self, batch: list[Any]) -> dict[str, Optional[Tensor]]:
        """Collate a list of dataset items into padded tensors.

        Args:
            batch: List of :class:`~trail.data.SentimentItem`,
                   :class:`~trail.data.QAItem`, or :class:`~trail.data.MTItem`
                   instances.

        Returns:
            Dictionary with keys:

            - ``input_ids``:              ``(N, L)``
            - ``attention_mask``:         ``(N, L)``
            - ``labels``:                 ``(N,)`` or ``None`` for MT
            - ``parallel_en_input_ids``:  ``(N, L)`` or ``None``
            - ``parallel_en_attention_mask``: ``(N, L)`` or ``None``
            - ``noisy_input_ids``:        ``(N, L)`` or ``None``
            - ``noisy_attention_mask``:   ``(N, L)`` or ``None``
        """
        if isinstance(batch[0], SentimentItem):
            return self._collate_sentiment(batch)  # type: ignore[arg-type]
        if isinstance(batch[0], QAItem):
            return self._collate_qa(batch)         # type: ignore[arg-type]
        if isinstance(batch[0], MTItem):
            return self._collate_mt(batch)         # type: ignore[arg-type]
        raise TypeError(f"Unsupported batch item type: {type(batch[0]).__name__}")

    def _collate_sentiment(self, batch: list[SentimentItem]) -> dict[str, Optional[Tensor]]:
        input_ids = _pad_ids([item.input_ids for item in batch], self.pad_id)
        attn_mask = _pad_ids([item.attention_mask for item in batch])
        labels = torch.tensor([item.label for item in batch], dtype=torch.long)
        par_ids = _pad_ids([item.parallel_en_ids for item in batch], self.pad_id)
        par_mask = _pad_ids([item.parallel_en_mask for item in batch])
        noisy_ids = _pad_ids([item.noisy_ids for item in batch], self.pad_id)
        noisy_mask = _pad_ids([item.noisy_mask for item in batch])
        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "labels": labels,
            "parallel_en_input_ids": par_ids,
            "parallel_en_attention_mask": par_mask,
            "noisy_input_ids": noisy_ids,
            "noisy_attention_mask": noisy_mask,
        }

    def _collate_qa(self, batch: list[QAItem]) -> dict[str, Optional[Tensor]]:
        input_ids = _pad_ids([item.input_ids for item in batch], self.pad_id)
        attn_mask = _pad_ids([item.attention_mask for item in batch])
        start_positions = torch.tensor(
            [item.answer_start for item in batch], dtype=torch.long
        )
        end_positions = torch.tensor(
            [item.answer_end for item in batch], dtype=torch.long
        )
        par_ids = _pad_ids([item.parallel_en_ids for item in batch], self.pad_id)
        par_mask = _pad_ids([item.parallel_en_mask for item in batch])
        noisy_ids = _pad_ids([item.noisy_ids for item in batch], self.pad_id)
        noisy_mask = _pad_ids([item.noisy_mask for item in batch])
        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "labels": start_positions,          # primary label for task loss
            "start_positions": start_positions,
            "end_positions": end_positions,
            "parallel_en_input_ids": par_ids,
            "parallel_en_attention_mask": par_mask,
            "noisy_input_ids": noisy_ids,
            "noisy_attention_mask": noisy_mask,
        }

    def _collate_mt(self, batch: list[MTItem]) -> dict[str, Optional[Tensor]]:
        src_ids = _pad_ids([item.source_ids for item in batch], self.pad_id)
        tgt_ids = _pad_ids([item.target_ids for item in batch], self.pad_id)
        noisy_ids = _pad_ids([item.noisy_ids for item in batch], self.pad_id)
        return {
            "input_ids": src_ids,
            "attention_mask": (src_ids != self.pad_id).long() if src_ids is not None else None,
            "labels": tgt_ids,
            "parallel_en_input_ids": None,
            "parallel_en_attention_mask": None,
            "noisy_input_ids": noisy_ids,
            "noisy_attention_mask": (noisy_ids != self.pad_id).long() if noisy_ids is not None else None,
        }
