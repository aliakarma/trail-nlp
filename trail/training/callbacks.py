"""Training callbacks for checkpointing and early stopping."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from trail.utils.io import save_checkpoint
from trail.utils.logging import get_logger

logger = get_logger(__name__)


class BestModelCheckpoint:
    """Saves the checkpoint whenever a monitored metric improves.

    Args:
        save_dir:   Directory to save checkpoints.
        monitor:    Metric name to monitor (higher is better).
        save_top_k: Maximum number of checkpoints to retain.

    Example::
        cb = BestModelCheckpoint(save_dir=Path("outputs/checkpoints/run1"))
        cb.step(model, optimizer, epoch=2, metrics={"trust_index": 0.907})
    """

    def __init__(
        self,
        save_dir: Path,
        monitor: str = "trust_index",
        save_top_k: int = 2,
    ) -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.save_top_k = save_top_k
        self._best_score: float = float("-inf")
        self._saved_checkpoints: list[tuple[float, Path]] = []

    def step(
        self,
        model: Any,
        optimizer: Any,
        epoch: int,
        metrics: dict[str, float],
        extra: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Save a checkpoint if the monitored metric improved.

        Args:
            model:     Model instance with ``state_dict()``.
            optimizer: Optimiser instance with ``state_dict()``.
            epoch:     Current epoch index (0-based).
            metrics:   Dictionary of evaluation metrics.
            extra:     Optional additional data to store in the checkpoint.

        Returns:
            ``True`` if a new best checkpoint was saved, ``False`` otherwise.
        """
        score = metrics.get(self.monitor, float("-inf"))
        is_best = score > self._best_score

        ckpt_path = self.save_dir / f"epoch_{epoch:03d}_{self.monitor}_{score:.4f}.pt"
        state: dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "trust_threshold": extra.get("trust_threshold") if extra else None,
        }
        save_checkpoint(state, ckpt_path, is_best=is_best)

        self._saved_checkpoints.append((score, ckpt_path))
        self._saved_checkpoints.sort(key=lambda x: x[0], reverse=True)

        # Remove oldest low-scoring checkpoints beyond save_top_k
        while len(self._saved_checkpoints) > self.save_top_k:
            _, old_path = self._saved_checkpoints.pop()
            if old_path.exists() and "best_model" not in old_path.name:
                old_path.unlink()
                logger.debug("Removed old checkpoint: %s", old_path)

        if is_best:
            self._best_score = score
            logger.info(
                "New best %s=%.4f at epoch %d → %s",
                self.monitor, score, epoch, ckpt_path.name,
            )

        return is_best


class EarlyStopping:
    """Stop training when a monitored metric stops improving.

    Args:
        patience:   Number of epochs without improvement before stopping.
        monitor:    Metric name to monitor (higher is better).
        min_delta:  Minimum improvement to count as improvement.

    Example::
        stopper = EarlyStopping(patience=3)
        for epoch in range(100):
            if stopper.step({"trust_index": ti}):
                break
    """

    def __init__(
        self,
        patience: int = 3,
        monitor: str = "trust_index",
        min_delta: float = 1e-4,
    ) -> None:
        self.patience = patience
        self.monitor = monitor
        self.min_delta = min_delta
        self._best_score: float = float("-inf")
        self._wait: int = 0

    def step(self, metrics: dict[str, float]) -> bool:
        """Update the stopper with the latest metrics.

        Args:
            metrics: Dictionary of evaluation metrics from the current epoch.

        Returns:
            ``True`` if training should stop, ``False`` otherwise.
        """
        score = metrics.get(self.monitor, float("-inf"))
        if score > self._best_score + self.min_delta:
            self._best_score = score
            self._wait = 0
        else:
            self._wait += 1
            logger.info(
                "EarlyStopping: no improvement in '%s' for %d/%d epochs.",
                self.monitor, self._wait, self.patience,
            )

        return self._wait >= self.patience
