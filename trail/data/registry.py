"""Data module registry: build datasets and data loaders from config."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from omegaconf import DictConfig
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from trail.data.collator import TrailCollator
from trail.data.dataset import TrailDataset


def build_tokenizer(cfg: DictConfig) -> PreTrainedTokenizerBase:
    """Load the tokeniser for the configured model checkpoint.

    Args:
        cfg: Full Hydra config. Uses ``cfg.model.pretrained_checkpoint``.

    Returns:
        A HuggingFace tokeniser with a guaranteed pad token.
    """
    checkpoint: str = cfg.model.pretrained_checkpoint
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_dataloader(
    cfg: DictConfig,
    tokenizer: PreTrainedTokenizerBase,
    split: str,
    data_dir: Optional[Path] = None,
    shuffle: Optional[bool] = None,
) -> DataLoader:  # type: ignore[type-arg]
    """Build a :class:`~torch.utils.data.DataLoader` from a Hydra config.

    Args:
        cfg:       Full Hydra config.
        tokenizer: Pre-loaded HuggingFace tokeniser.
        split:     Dataset split: ``'train'``, ``'dev'``, or ``'test'``.
        data_dir:  Override for the data directory. Defaults to the
                   project's ``data/saraiki_trust_bench`` directory.
        shuffle:   Override for shuffling. Defaults to ``True`` for
                   ``'train'`` splits and ``False`` otherwise.

    Returns:
        A configured :class:`~torch.utils.data.DataLoader`.
    """
    dataset = TrailDataset(
        split=split,
        task=cfg.data.task,
        language=cfg.data.language,
        tokenizer=tokenizer,
        data_dir=data_dir,
        max_seq_length=int(cfg.data.max_seq_length),
        return_parallel=bool(cfg.data.get("return_parallel", True)),
        return_noisy=bool(cfg.data.get("return_noisy", True)),
        return_dialect=bool(cfg.data.get("return_dialect", True)),
    )

    collator = TrailCollator(
        tokenizer=tokenizer,
        max_length=int(cfg.data.max_seq_length),
    )

    do_shuffle = shuffle if shuffle is not None else (split == "train")

    return DataLoader(
        dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=do_shuffle,
        collate_fn=collator,
        num_workers=int(cfg.training.get("dataloader_num_workers", 0)),
        pin_memory=bool(cfg.training.get("pin_memory", False)),
        drop_last=(split == "train"),
    )
