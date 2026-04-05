"""Model definitions: XLM-RoBERTa classifier and LLaMA-7B LoRA wrapper."""

from __future__ import annotations

from trail.models.llama_lora import LlamaLoraClassifier
from trail.models.registry import MODEL_REGISTRY, build_model
from trail.models.xlmr_classifier import XLMRClassifier

__all__: list[str] = [
    "XLMRClassifier",
    "LlamaLoraClassifier",
    "build_model",
    "MODEL_REGISTRY",
]
