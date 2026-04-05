"""Model registry: maps config names to model constructors."""

from __future__ import annotations

import torch.nn as nn
from omegaconf import DictConfig

from trail.models.llama_lora import LlamaLoraClassifier
from trail.models.xlmr_classifier import XLMRClassifier

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "xlmr": XLMRClassifier,
    "llama_lora": LlamaLoraClassifier,
}


def build_model(cfg: DictConfig) -> nn.Module:
    """Instantiate a model from a Hydra model sub-config.

    Args:
        cfg: The ``model`` sub-config. Must contain a ``name`` key matching
            a key in :data:`MODEL_REGISTRY`.

    Returns:
        A configured, untrained ``nn.Module`` instance.

    Raises:
        ValueError: If ``cfg.model.name`` is not in the registry.

    Example::
        model = build_model(cfg.model)
    """
    name: str = str(cfg.name)
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. "
            f"Available models: {sorted(MODEL_REGISTRY.keys())}."
        )
    return MODEL_REGISTRY[name](cfg)
