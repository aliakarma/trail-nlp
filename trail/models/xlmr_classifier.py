"""XLM-RoBERTa classifier with alignment-layer representation extraction."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch import Tensor
from transformers import AutoConfig, AutoModel
from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions

from trail.utils.logging import get_logger

logger = get_logger(__name__)


class XLMRClassifier(nn.Module):
    """XLM-RoBERTa encoder with a linear classification head.

    Wraps ``AutoModel.from_pretrained`` and exposes:

    - :meth:`forward`: returns logits and optionally all hidden states.
    - :meth:`get_representation`: returns the pooled encoder representation
      from a specified layer (used by :class:`~trail.losses.AlignmentLoss`).

    The default pooling strategy is ``'cls'`` (``[CLS]`` token representation),
    consistent with the experimental setup in the paper (Section 5.1).

    Args:
        cfg: Hydra model sub-config with keys:
            ``pretrained_checkpoint``, ``num_labels``, ``alignment_layer``,
            ``pooling``, ``hidden_dropout_prob``, ``classifier_dropout``.

    Example::
        model = XLMRClassifier(cfg.model)
        logits = model(input_ids, attention_mask)
        repr_vec = model.get_representation(input_ids, attention_mask, layer_idx=-1)
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()

        self.pretrained_checkpoint: str = cfg.pretrained_checkpoint
        self.num_labels: int = int(cfg.num_labels)
        self.alignment_layer: int = int(cfg.get("alignment_layer", -1))
        self.pooling: str = str(cfg.get("pooling", "cls"))
        self.classifier_dropout_rate: float = float(cfg.get("classifier_dropout", 0.1))
        self.task: str = str(cfg.get("task", "sentiment"))

        logger.info(
            "Loading XLM-R from '%s' (num_labels=%d, pooling=%s, task=%s).",
            self.pretrained_checkpoint,
            self.num_labels,
            self.pooling,
            self.task,
        )

        hf_config = AutoConfig.from_pretrained(
            self.pretrained_checkpoint,
            num_labels=self.num_labels,
            output_hidden_states=True,
        )
        self.encoder: nn.Module = AutoModel.from_pretrained(
            self.pretrained_checkpoint,
            config=hf_config,
        )
        hidden_size: int = hf_config.hidden_size

        self.classifier_dropout = nn.Dropout(p=self.classifier_dropout_rate)
        
        if self.task == "sentiment":
            self.classifier = nn.Linear(hidden_size, self.num_labels)
            nn.init.xavier_uniform_(self.classifier.weight)
            nn.init.zeros_(self.classifier.bias)
        elif self.task == "qa":
            self.classifier = nn.Linear(hidden_size, 2)
            nn.init.xavier_uniform_(self.classifier.weight)
            nn.init.zeros_(self.classifier.bias)
        elif self.task == "mt":
            self.classifier = nn.Linear(hidden_size, hf_config.vocab_size)
            self.classifier.weight = self.encoder.embeddings.word_embeddings.weight
            nn.init.zeros_(self.classifier.bias)
        else:
            self.classifier = nn.Linear(hidden_size, self.num_labels)
            nn.init.xavier_uniform_(self.classifier.weight)
            nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        labels: Optional[Tensor] = None,
        return_hidden_states: bool = False,
    ) -> Tensor:
        """Encode inputs and produce classification logits.

        Args:
            input_ids:           ``(N, L)`` token IDs.
            attention_mask:      ``(N, L)`` binary mask (1 = real token).
            labels:              ``(N,)`` optional labels (unused here; kept
                                 for API compatibility with HF Trainer).
            return_hidden_states: If ``True``, returns a tuple
                                 ``(logits, all_hidden_states)`` instead of
                                 just ``logits``.

        Returns:
            ``(N, K)`` logits, or ``((N, K), tuple_of_hidden_states)``
            when ``return_hidden_states=True``.
        """
        outputs: BaseModelOutputWithPoolingAndCrossAttentions = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        if self.task == "sentiment":
            pooled = self._pool(outputs, attention_mask)              # (N, d)
            pooled = self.classifier_dropout(pooled)
            logits = self.classifier(pooled)                          # (N, K)
        else:
            sequence_output = outputs.hidden_states[-1]                # (N, L, d)
            sequence_output = self.classifier_dropout(sequence_output)
            logits = self.classifier(sequence_output)                  # (N, L, K)

        if return_hidden_states:
            return logits, outputs.hidden_states
        return logits

    def get_representation(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        layer_idx: Optional[int] = None,
    ) -> Tensor:
        """Return the pooled encoder representation from a specified layer.

        Used by :class:`~trail.losses.AlignmentLoss` to compute the
        cross-lingual representation gap :math:`\\delta_i`.

        Args:
            input_ids:      ``(N, L)`` token IDs.
            attention_mask: ``(N, L)`` binary mask.
            layer_idx:      Index of the transformer layer to pool.
                            -1 (default) selects the final layer.
                            0 selects the embedding layer.

        Returns:
            ``(N, d)`` pooled representation tensor.
        """
        if layer_idx is None:
            layer_idx = self.alignment_layer

        outputs: BaseModelOutputWithPoolingAndCrossAttentions = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        # hidden_states: tuple of (n_layers + 1) tensors of shape (N, L, d)
        hidden = outputs.hidden_states[layer_idx]                 # (N, L, d)
        return self._pool_hidden(hidden, attention_mask)          # (N, d)

    def _pool(
        self,
        outputs: BaseModelOutputWithPoolingAndCrossAttentions,
        attention_mask: Tensor,
    ) -> Tensor:
        """Pool the final-layer hidden states according to ``self.pooling``.

        Args:
            outputs:        Full encoder output.
            attention_mask: ``(N, L)`` binary mask.

        Returns:
            ``(N, d)`` pooled representation.
        """
        final_hidden: Tensor = outputs.hidden_states[-1]          # (N, L, d)
        return self._pool_hidden(final_hidden, attention_mask)

    def _pool_hidden(self, hidden: Tensor, attention_mask: Tensor) -> Tensor:
        """Apply the configured pooling strategy to a hidden state tensor.

        Args:
            hidden:         ``(N, L, d)`` hidden state tensor.
            attention_mask: ``(N, L)`` binary mask.

        Returns:
            ``(N, d)`` pooled representation.

        Raises:
            ValueError: If ``self.pooling`` is not a recognised strategy.
        """
        if self.pooling == "cls":
            return hidden[:, 0, :]                                # (N, d)

        if self.pooling == "mean":
            mask_expanded = attention_mask.unsqueeze(-1).float()  # (N, L, 1)
            sum_hidden = (hidden * mask_expanded).sum(dim=1)      # (N, d)
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)   # (N, 1)
            return sum_hidden / sum_mask                          # (N, d)

        if self.pooling == "max":
            mask_expanded = attention_mask.unsqueeze(-1).bool()
            hidden_masked = hidden.masked_fill(~mask_expanded, float("-inf"))
            return hidden_masked.max(dim=1).values                # (N, d)

        raise ValueError(
            f"Unknown pooling strategy '{self.pooling}'. "
            f"Expected one of: 'cls', 'mean', 'max'."
        )
