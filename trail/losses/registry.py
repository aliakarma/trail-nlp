"""Loss function registry: maps config names to loss constructors."""

from __future__ import annotations

from omegaconf import DictConfig

from trail.losses.trail_loss import TrailLoss


def build_loss(cfg: DictConfig) -> TrailLoss:
    """Instantiate a :class:`TrailLoss` from a Hydra loss config section.

    Args:
        cfg: The ``loss`` sub-config from a Hydra experiment config.
            Expected keys: ``lambda_task``, ``lambda_align``, ``lambda_calib``,
            ``lambda_ent``, ``mmce_kernel``, ``mmce_sigma``.

    Returns:
        A configured :class:`TrailLoss` instance.
    """
    return TrailLoss(
        lambda_task=float(cfg.get("lambda_task", 1.0)),
        lambda_align=float(cfg.get("lambda_align", 1.0)),
        lambda_calib=float(cfg.get("lambda_calib", 1.0)),
        lambda_ent=float(cfg.get("lambda_ent", 1.0)),
        mmce_kernel=cfg.get("mmce_kernel", "laplace"),
        mmce_sigma=float(cfg.get("mmce_sigma", 0.4)),
    )
