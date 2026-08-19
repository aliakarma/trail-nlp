"""TRAIL multi-objective loss: the core training objective of the paper.

.. math::

    \\mathcal{L}_{\\text{total}} = \\mathcal{L}_{\\text{task}}
        + \\lambda_1 \\mathcal{L}_{\\text{align}}
        + \\lambda_2 \\mathcal{L}_{\\text{calib}}
        + \\lambda_3 \\mathcal{L}_{\\text{ent}}

Reference: Section 4.2 of the TRAIL paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from trail.losses.alignment import AlignmentLoss
from trail.losses.entropy_reg import EntropyRegulariser
from trail.losses.mmce import MMCELoss


@dataclass
class TrailLossOutput:
    """Named output of :class:`TrailLoss`.

    Each field is a scalar ``Tensor`` retaining gradients so that individual
    components can be logged to W&B without additional computation.

    Attributes:
        total:  Weighted sum of all four loss terms.
        task:   Cross-entropy task loss :math:`\\mathcal{L}_{\\text{task}}`.
        align:  Cosine alignment loss :math:`\\lambda_1 \\mathcal{L}_{\\text{align}}`.
        calib:  MMCE calibration loss :math:`\\lambda_2 \\mathcal{L}_{\\text{calib}}`.
        ent:    Entropy regularisation :math:`\\lambda_3 \\mathcal{L}_{\\text{ent}}`.
    """

    total: Tensor
    task: Tensor
    align: Tensor
    calib: Tensor
    ent: Tensor

    def as_dict(self) -> dict[str, float]:
        """Return a ``{name: float}`` mapping for logging.

        Returns:
            Dictionary with keys ``loss/total``, ``loss/task``,
            ``loss/align``, ``loss/calib``, ``loss/ent``.
        """
        return {
            "loss/total": self.total.item(),
            "loss/task": self.task.item(),
            "loss/align": self.align.item(),
            "loss/calib": self.calib.item(),
            "loss/ent": self.ent.item(),
        }


class TrailLoss(nn.Module):
    """TRAIL multi-objective training loss.

    Combines four loss terms into a single differentiable objective:

    1. **Task loss** (:math:`\\mathcal{L}_{\\text{task}}`): cross-entropy over
       source-language labelled examples.
    2. **Alignment loss** (:math:`\\mathcal{L}_{\\text{align}}`): cosine distance
       between paired source-language and English encoder representations.
    3. **Calibration loss** (:math:`\\mathcal{L}_{\\text{calib}}`): MMCE
       differentiable calibration surrogate (Kumar et al., 2018).
    4. **Entropy regulariser** (:math:`\\mathcal{L}_{\\text{ent}}`): negative
       predictive entropy, penalising overconfident probability collapse.

    Args:
        lambda_task:  Weight for :math:`\\mathcal{L}_{\\text{task}}`. Default 1.0.
        lambda_align: Weight for :math:`\\mathcal{L}_{\\text{align}}`. Default 1.0.
        lambda_calib: Weight for :math:`\\mathcal{L}_{\\text{calib}}`. Default 1.0.
        lambda_ent:   Weight for :math:`\\mathcal{L}_{\\text{ent}}`. Default 1.0.
        mmce_kernel:  Kernel type for MMCE. ``'laplace'`` (default) or ``'rbf'``.
        mmce_sigma:   MMCE kernel bandwidth. Default 0.4.
        label_smoothing: Optional label smoothing for the task loss. Default 0.0.

    Example::
        loss_fn = TrailLoss(lambda_align=1.0, lambda_calib=1.0, lambda_ent=1.0)
        output = loss_fn(logits, labels, src_repr, tgt_repr)
        output.total.backward()
        print(output.as_dict())
    """

    def __init__(
        self,
        lambda_task: float = 1.0,
        lambda_align: float = 1.0,
        lambda_calib: float = 1.0,
        lambda_ent: float = 1.0,
        mmce_kernel: Literal["laplace", "rbf"] = "laplace",
        mmce_sigma: float = 0.4,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.lambda_task = lambda_task
        self.lambda_align = lambda_align
        self.lambda_calib = lambda_calib
        self.lambda_ent = lambda_ent
        self.label_smoothing = label_smoothing

        self._align_loss = AlignmentLoss()
        self._calib_loss = MMCELoss(kernel=mmce_kernel, sigma=mmce_sigma)
        self._ent_loss = EntropyRegulariser()

    def forward(
        self,
        logits: Tensor,
        labels: Tensor,
        src_repr: Optional[Tensor] = None,
        tgt_repr: Optional[Tensor] = None,
        end_positions: Optional[Tensor] = None,
    ) -> TrailLossOutput:
        """Compute the TRAIL composite loss.

        Args:
            logits:   Model output logits for source-language inputs.
            labels:   Integer ground-truth labels.
            src_repr: Encoder representations of source parallel inputs.
            tgt_repr: Encoder representations of target parallel inputs.
            end_positions: Extractive QA end span indices (optional).

        Returns:
            :class:`TrailLossOutput` with total, task, align, calib, and ent terms.
        """
        device = logits.device

        # ── Task loss, Calibration, and Entropy calculation based on task head shape ──
        if end_positions is not None:
            # QA: logits shape is (N, L, 2), labels is start_positions, end_positions is end_positions
            start_logits = logits[:, :, 0]
            end_logits = logits[:, :, 1]
            
            l_task = (
                F.cross_entropy(start_logits, labels, label_smoothing=self.label_smoothing)
                + F.cross_entropy(end_logits, end_positions, label_smoothing=self.label_smoothing)
            ) / 2.0
            
            if self.lambda_calib > 0.0:
                l_calib = self._calib_loss(start_logits, labels)
            else:
                l_calib = torch.tensor(0.0, device=device, requires_grad=False)
                
            if self.lambda_ent > 0.0:
                l_ent = (self._ent_loss(start_logits) + self._ent_loss(end_logits)) / 2.0
            else:
                l_ent = torch.tensor(0.0, device=device, requires_grad=False)

        elif logits.dim() == 3:
            # MT: logits shape is (N, L, V), labels is target sequence shape (N, L)
            mask = (labels != 0) & (labels != -100)
            if mask.any():
                flat_logits = logits[mask]
                flat_labels = labels[mask]
                
                l_task = F.cross_entropy(flat_logits, flat_labels, label_smoothing=self.label_smoothing)
                
                if self.lambda_calib > 0.0:
                    l_calib = self._calib_loss(flat_logits, flat_labels)
                else:
                    l_calib = torch.tensor(0.0, device=device, requires_grad=False)
                    
                if self.lambda_ent > 0.0:
                    l_ent = self._ent_loss(flat_logits)
                else:
                    l_ent = torch.tensor(0.0, device=device, requires_grad=False)
            else:
                l_task = torch.tensor(0.0, device=device, requires_grad=True)
                l_calib = torch.tensor(0.0, device=device, requires_grad=False)
                l_ent = torch.tensor(0.0, device=device, requires_grad=False)

        else:
            # Classification: Sentiment
            l_task = F.cross_entropy(
                logits, labels, label_smoothing=self.label_smoothing
            )
            
            if self.lambda_calib > 0.0:
                l_calib = self._calib_loss(logits, labels)
            else:
                l_calib = torch.tensor(0.0, device=device, requires_grad=False)
                
            if self.lambda_ent > 0.0:
                l_ent = self._ent_loss(logits)
            else:
                l_ent = torch.tensor(0.0, device=device, requires_grad=False)

        # ── Alignment loss ────────────────────────────────────────────────
        if self.lambda_align > 0.0:
            if src_repr is None or tgt_repr is None:
                raise ValueError(
                    "src_repr and tgt_repr must be provided when lambda_align > 0."
                )
            l_align = self._align_loss(src_repr, tgt_repr)
        else:
            l_align = torch.tensor(0.0, device=device, requires_grad=False)

        # ── Weighted combination ──────────────────────────────────────────
        total = (
            self.lambda_task * l_task
            + self.lambda_align * l_align
            + self.lambda_calib * l_calib
            + self.lambda_ent * l_ent
        )

        return TrailLossOutput(
            total=total,
            task=self.lambda_task * l_task,
            align=self.lambda_align * l_align,
            calib=self.lambda_calib * l_calib,
            ent=self.lambda_ent * l_ent,
        )

    def extra_repr(self) -> str:
        return (
            f"lambda_task={self.lambda_task}, lambda_align={self.lambda_align}, "
            f"lambda_calib={self.lambda_calib}, lambda_ent={self.lambda_ent}"
        )
