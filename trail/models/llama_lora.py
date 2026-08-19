"""LLaMA-7B with LoRA adapters for classification and span-extraction tasks."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch import Tensor
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from trail.utils.logging import get_logger

logger = get_logger(__name__)

# LoRA is applied to these projection matrices (Section 5.1 of paper)
DEFAULT_LORA_TARGET_MODULES: list[str] = ["q_proj", "v_proj"]


class LlamaLoraClassifier(nn.Module):
    """LLaMA-7B with LoRA adapters and a linear classification head.

    Applies LoRA to the query and value projection matrices of every
    transformer attention layer. The alignment representation is obtained
    by mean-pooling over the final transformer layer's non-padding tokens
    (since causal LMs have no ``[CLS]`` token).

    The interface mirrors :class:`~trail.models.XLMRClassifier` so both
    models can be used interchangeably by the training loop.

    Args:
        cfg: Hydra model sub-config with keys:
            ``pretrained_checkpoint``, ``num_labels``, ``lora_r``,
            ``lora_alpha``, ``lora_dropout``, ``lora_target_modules``,
            ``alignment_layer``, ``pooling``.

    Example::
        model = LlamaLoraClassifier(cfg.model)
        logits = model(input_ids, attention_mask)
        repr_vec = model.get_representation(input_ids, attention_mask)
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()

        self.pretrained_checkpoint: str = cfg.pretrained_checkpoint
        self.num_labels: int = int(cfg.num_labels)
        self.alignment_layer: int = int(cfg.get("alignment_layer", -1))
        self.pooling: str = str(cfg.get("pooling", "mean_last"))
        self.lora_r: int = int(cfg.get("lora_r", 16))
        self.lora_alpha: int = int(cfg.get("lora_alpha", 16))
        self.lora_dropout: float = float(cfg.get("lora_dropout", 0.05))
        self.task: str = str(cfg.get("task", "sentiment"))
        target_modules_raw = cfg.get("lora_target_modules", DEFAULT_LORA_TARGET_MODULES)
        self.lora_target_modules: list[str] = list(target_modules_raw)

        logger.info(
            "Loading LLaMA from '%s' with LoRA (r=%d, α=%d, task=%s).",
            self.pretrained_checkpoint,
            self.lora_r,
            self.lora_alpha,
            self.task,
        )

        try:
            from peft import LoraConfig, TaskType, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "peft is required for LLaMA LoRA. Install with: pip install peft>=0.10.0"
            ) from exc

        hf_config = AutoConfig.from_pretrained(
            self.pretrained_checkpoint,
            output_hidden_states=True,
        )
        base_model: nn.Module = AutoModelForCausalLM.from_pretrained(
            self.pretrained_checkpoint,
            config=hf_config,
            torch_dtype=torch.bfloat16,
        )

        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=self.lora_target_modules,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        self.encoder: nn.Module = get_peft_model(base_model, lora_config)
        self.encoder.print_trainable_parameters()

        hidden_size: int = hf_config.hidden_size
        self.classifier_dropout = nn.Dropout(p=0.1)
        
        if self.task == "sentiment":
            self.classifier = nn.Linear(hidden_size, self.num_labels)
            nn.init.xavier_uniform_(self.classifier.weight)
            nn.init.zeros_(self.classifier.bias)
        elif self.task == "qa":
            self.classifier = nn.Linear(hidden_size, 2)
            nn.init.xavier_uniform_(self.classifier.weight)
            nn.init.zeros_(self.classifier.bias)
        # MT does not need self.classifier as it uses the causal language modeling head directly

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        labels: Optional[Tensor] = None,
        return_hidden_states: bool = False,
    ) -> Tensor:
        """Encode inputs and produce task-specific outputs.

        Args:
            input_ids:           ``(N, L)`` token IDs.
            attention_mask:      ``(N, L)`` binary mask.
            labels:              Unused; kept for API compatibility.
            return_hidden_states: If ``True``, return ``(logits, hidden_states)``.

        Returns:
            ``(N, K)`` logits (or tuple when ``return_hidden_states=True``).
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden_states = outputs.hidden_states    # tuple of (N, L, d) tensors

        if self.task == "mt":
            logits = outputs.logits
        elif self.task == "sentiment":
            pooled = self._mean_pool(hidden_states[-1], attention_mask)   # (N, d)
            pooled = self.classifier_dropout(pooled)
            logits = self.classifier(pooled)                              # (N, K)
        else: # qa
            sequence_output = hidden_states[-1]                           # (N, L, d)
            sequence_output = self.classifier_dropout(sequence_output)
            logits = self.classifier(sequence_output)                     # (N, L, 2)

        if return_hidden_states:
            return logits, hidden_states
        return logits

    def get_representation(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        layer_idx: Optional[int] = None,
    ) -> Tensor:
        """Return mean-pooled representation from the specified layer.

        Args:
            input_ids:      ``(N, L)`` token IDs.
            attention_mask: ``(N, L)`` binary mask.
            layer_idx:      Layer index (-1 = final layer).

        Returns:
            ``(N, d)`` pooled representation.
        """
        if layer_idx is None:
            layer_idx = self.alignment_layer

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden = outputs.hidden_states[layer_idx]   # (N, L, d)
        return self._mean_pool(hidden, attention_mask)

    @staticmethod
    def _mean_pool(hidden: Tensor, attention_mask: Tensor) -> Tensor:
        """Mean-pool non-padding token representations.

        Args:
            hidden:         ``(N, L, d)`` hidden state tensor.
            attention_mask: ``(N, L)`` binary mask (1 = real token).

        Returns:
            ``(N, d)`` mean-pooled representation.
        """
        mask_expanded = attention_mask.unsqueeze(-1).float()      # (N, L, 1)
        sum_hidden = (hidden.float() * mask_expanded).sum(dim=1)  # (N, d)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)       # (N, 1)
        return sum_hidden / sum_mask                              # (N, d)
