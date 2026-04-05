"""Cosine alignment loss for cross-lingual representation alignment.

Minimising this loss pulls paired source-language and English encoder
representations into geometric proximity, reducing the cross-lingual gap
:math:`\\delta_i` (Section 2.2 of the paper).
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# Numerical stability constant for cosine similarity normalisation
_COSINE_EPS: float = 1e-8


class AlignmentLoss(nn.Module):
    """Cosine alignment loss between parallel source and target representations.

    .. math::

        \\mathcal{L}_{\\text{align}} = \\frac{1}{M} \\sum_{i=1}^M
        \\left(1 - \\frac{h_\\theta(x_i^{\\text{sr}}) \\cdot h_\\theta(x_i^{\\text{en}})}
        {\\|h_\\theta(x_i^{\\text{sr}})\\|\\,\\|h_\\theta(x_i^{\\text{en}})\\|}\\right)

    This loss requires only positive pairs (semantically equivalent parallel
    sentences) and does not require negative sampling, making it suitable for
    low-resource settings where constructing hard negatives is infeasible.

    The loss value lies in :math:`[0, 2]`:

    - 0.0 → representations are identical (perfect alignment)
    - 1.0 → representations are orthogonal
    - 2.0 → representations are anti-parallel (worst case)

    Args:
        reduction: ``'mean'`` (default) or ``'sum'`` over the batch.
        eps: Small value for numerical stability in cosine normalisation.

    Example::
        loss_fn = AlignmentLoss()
        loss = loss_fn(src_repr, tgt_repr)
        loss.backward()
    """

    def __init__(
        self,
        reduction: Literal["mean", "sum"] = "mean",
        eps: float = _COSINE_EPS,
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "sum"):
            raise ValueError(f"reduction must be 'mean' or 'sum', got '{reduction}'.")
        self.reduction = reduction
        self.eps = eps

    def forward(self, src_repr: Tensor, tgt_repr: Tensor) -> Tensor:
        """Compute the cosine alignment loss.

        Args:
            src_repr: ``(M, d)`` encoder representations for source-language
                (e.g. Saraiki) parallel inputs.
            tgt_repr: ``(M, d)`` encoder representations for the corresponding
                target-language (e.g. English) parallel inputs.

        Returns:
            Scalar alignment loss in ``[0, 2]``.

        Raises:
            ValueError: If ``src_repr`` and ``tgt_repr`` have incompatible shapes.
        """
        if src_repr.shape != tgt_repr.shape:
            raise ValueError(
                f"src_repr and tgt_repr must have identical shapes; "
                f"got {src_repr.shape} vs {tgt_repr.shape}."
            )
        if src_repr.ndim != 2:
            raise ValueError(
                f"Representations must be 2-D (M, d), got shape {src_repr.shape}."
            )

        cos_sim = F.cosine_similarity(src_repr, tgt_repr, dim=-1, eps=self.eps)  # (M,)
        per_sample_loss = 1.0 - cos_sim  # (M,), values in [0, 2]

        if self.reduction == "mean":
            return per_sample_loss.mean()
        return per_sample_loss.sum()

    def extra_repr(self) -> str:
        return f"reduction={self.reduction!r}, eps={self.eps}"
