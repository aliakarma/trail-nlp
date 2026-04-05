"""Entropy regulariser: prevents overconfident probability collapse.

Minimising the negative entropy encourages the model to maintain
appropriately diffuse probability distributions, counteracting the
degenerate solution where the model achieves low MMCE by assigning
near-unit probability to a single class on every input.
"""

from __future__ import annotations

from typing import Literal

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# Clamp value to prevent log(0) instability
_LOG_EPS: float = 1e-8


class EntropyRegulariser(nn.Module):
    """Negative entropy regulariser.

    .. math::

        \\mathcal{L}_{\\text{ent}}(\\theta) =
        -\\frac{1}{N} \\sum_{i=1}^N \\mathcal{H}(f_\\theta(x_i^{\\text{sr}}))

    where :math:`\\mathcal{H}(p) = -\\sum_k p_k \\log p_k` is the Shannon
    entropy of the predicted distribution.

    **Interpretation:** Minimising :math:`\\mathcal{L}_{\\text{ent}}`
    (i.e. maximising :math:`-\\mathcal{L}_{\\text{ent}}`) encourages the model
    to maintain high predictive entropy, penalising sharply peaked distributions.
    Together with the MMCE calibration loss, this prevents a degenerate solution
    where the model is overconfident on every input (Proposition 4.1 in the paper).

    Args:
        reduction: ``'mean'`` (default) or ``'sum'`` over the batch.
        eps: Clamp value for log-probability stability.

    Example::
        reg = EntropyRegulariser()
        loss = reg(logits)   # negative: lower = higher entropy = better
        loss.backward()
    """

    def __init__(
        self,
        reduction: Literal["mean", "sum"] = "mean",
        eps: float = _LOG_EPS,
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "sum"):
            raise ValueError(f"reduction must be 'mean' or 'sum', got '{reduction}'.")
        self.reduction = reduction
        self.eps = eps

    def forward(self, logits: Tensor) -> Tensor:
        """Compute the negative entropy regularisation loss.

        Args:
            logits: ``(N, K)`` unnormalised model output logits.

        Returns:
            Scalar negative entropy value. Lower values indicate higher
            entropy (more uniformly distributed predictions). Minimising
            this term during training maximises predictive entropy.

        Raises:
            ValueError: If ``logits`` is not 2-D.
        """
        if logits.ndim != 2:
            raise ValueError(
                f"logits must be 2-D (N, K), got shape {logits.shape}."
            )

        # Use log_softmax for numerical stability: log p_k = logits_k - log Σ exp(logits)
        log_probs = F.log_softmax(logits, dim=-1)       # (N, K)
        probs = log_probs.exp()                         # (N, K)

        # H(p) = -Σ_k p_k log p_k  (per sample, shape (N,))
        entropy = -(probs * log_probs).sum(dim=-1)

        if self.reduction == "mean":
            mean_entropy = entropy.mean()
        else:
            mean_entropy = entropy.sum()

        # Return NEGATIVE entropy: minimising this = maximising H
        return -mean_entropy

    def extra_repr(self) -> str:
        return f"reduction={self.reduction!r}"
