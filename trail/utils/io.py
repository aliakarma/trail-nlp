"""File I/O utilities for checkpoints and result JSON files."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from trail.utils.logging import get_logger

logger = get_logger(__name__)


def save_json(data: dict[str, Any], path: Path | str) -> None:
    """Serialise ``data`` to a pretty-printed JSON file.

    Creates parent directories if they do not exist.

    Args:
        data: JSON-serialisable dictionary.
        path: Destination file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    logger.debug("Saved JSON → %s", path)


def load_json(path: Path | str) -> dict[str, Any]:
    """Load a JSON file and return its contents as a dictionary.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed dictionary.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)  # type: ignore[no-any-return]


def save_checkpoint(
    state: dict[str, Any],
    path: Path | str,
    is_best: bool = False,
) -> None:
    """Save a training checkpoint with :func:`torch.save`.

    Args:
        state: Dictionary containing model state dict, optimiser state,
            epoch index, and metric values.
        path: Destination ``.pt`` file path.
        is_best: If ``True``, also copies the checkpoint to
            ``<path.parent>/best_model.pt``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    logger.info("Checkpoint saved → %s", path)

    if is_best:
        best_path = path.parent / "best_model.pt"
        torch.save(state, best_path)
        logger.info("Best checkpoint updated → %s", best_path)


def load_checkpoint(path: Path | str) -> dict[str, Any]:
    """Load a checkpoint from disk.

    Args:
        path: Path to the ``.pt`` checkpoint file.

    Returns:
        The checkpoint dictionary produced by :func:`save_checkpoint`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint: dict[str, Any] = torch.load(path, map_location="cpu")
    logger.info("Checkpoint loaded ← %s", path)
    return checkpoint


def build_results_record(
    run_name: str,
    model: str,
    loss_variant: str,
    language: str,
    seed: int,
    metrics: dict[str, Any],
    per_task_metrics: dict[str, Any],
    trust_gated: dict[str, Any],
    training_info: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the canonical results JSON record matching the paper schema.

    Args:
        run_name: Unique run identifier, e.g. ``xlmr_trail_saraiki_seed42``.
        model: Model family string, e.g. ``xlmr``.
        loss_variant: One of ``trail``, ``noalign``, ``alignonly``.
        language: Target language, e.g. ``saraiki``.
        seed: Random seed used in this run.
        metrics: Aggregated metric dictionary.
        per_task_metrics: Per-task breakdown dictionary.
        trust_gated: Trust-gating threshold and coverage metrics.
        training_info: Training duration, hardware, epoch info.

    Returns:
        A dictionary ready for :func:`save_json`.
    """
    return {
        "run_name": run_name,
        "model": model,
        "loss_variant": loss_variant,
        "language": language,
        "seed": seed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "per_task_metrics": per_task_metrics,
        "trust_gated": trust_gated,
        "training": training_info,
    }


def md5_file(path: Path | str) -> str:
    """Compute the MD5 hex digest of a file.

    Args:
        path: File to hash.

    Returns:
        32-character lowercase hex string.
    """
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
