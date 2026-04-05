"""Maximum Mean Calibration Error (MMCE) — differentiable calibration surrogate.

Reference:
    Kumar et al., "Trainable Calibration Measures for Neural Networks from
    Kernel Mean Embeddings", ICML 2018.
    https://proceedings.mlr.press/v80/kumar18a.html
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# Default kernel bandwidth from the paper (Section 5.1)
DEFAULT_MMCE_SIGMA: float = 0.4


class MMCELoss(nn.Module):
    """Differentiable calibration loss via Maximum Mean Calibration Error.

    The MMCE is defined as:

    .. math::

        \\text{MMCE}^2 = \\frac{1}{N^2} \\sum_{i,j}
            (\\hat{p}_i - c_i)(\\hat{p}_j - c_j)\\, k(\\hat{p}_i, \\hat{p}_j)

    where :math:`\\hat{p}_i = \\max_k f_\\theta(x_i)_k` is the predicted
    confidence, :math:`c_i = \\mathbf{1}[\\hat{y}_i = y_i]` is the correctness
    indicator, and :math:`k` is a positive-definite kernel on :math:`[0, 1]`.

    Gradients flow through :math:`\\hat{p}_i = \\text{softmax}(\\text{logits}).\\max()`,
    which is differentiable everywhere except at probability ties (measure zero).

    Args:
        kernel: Kernel type. ``'laplace'`` (default) or ``'rbf'``.
        sigma: Kernel bandwidth. Default 0.4 as used in the paper.

    Example::
        loss_fn = MMCELoss(kernel="laplace", sigma=0.4)
        loss = loss_fn(logits, labels)
        loss.backward()
    """

    def __init__(
        self,
        kernel: Literal["laplace", "rbf"] = "laplace",
        sigma: float = DEFAULT_MMCE_SIGMA,
    ) -> None:
        super().__init__()
        if kernel not in ("laplace", "rbf"):
            raise ValueError(f"kernel must be 'laplace' or 'rbf', got '{kernel}'.")
        if sigma <= 0.0:
            raise ValueError(f"sigma must be positive, got {sigma}.")
        self.kernel = kernel
        self.sigma = sigma

    def forward(self, logits: Tensor, labels: Tensor) -> Tensor:
        """Compute the MMCE calibration loss.

        Args:
            logits: ``(N, K)`` unnormalised model output logits.
            labels: ``(N,)`` integer ground-truth class indices in ``[0, K)``.

        Returns:
            Scalar non-negative MMCE loss value. Zero implies perfect
            calibration on the given batch.

        Raises:
            ValueError: If ``logits`` and ``labels`` have incompatible shapes.
        """
        if logits.ndim != 2:
            raise ValueError(f"logits must be 2-D (N, K), got shape {logits.shape}.")
        if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
            raise ValueError(
                f"labels must be 1-D with length N={logits.shape[0]}, "
                f"got shape {labels.shape}."
            )

        probs = F.softmax(logits, dim=-1)          # (N, K)
        conf, pred = probs.max(dim=-1)             # (N,), (N,)
        correct = (pred == labels).float()         # (N,)
        residual = conf - correct                  # (N,)  signed calibration error

        kernel_matrix = self._kernel_matrix(conf, conf)   # (N, N)

        # MMCE² = (1/N²) Σ_ij  r_i · K(p̂_i, p̂_j) · r_j
        mmce_sq = (
            residual.unsqueeze(0) * kernel_matrix * residual.unsqueeze(1)
        ).mean()

        # Clamp to avoid tiny negative values from floating-point rounding
        return torch.clamp(mmce_sq, min=0.0)

    def _kernel_matrix(self, a: Tensor, b: Tensor) -> Tensor:
        """Compute the pairwise kernel matrix between two confidence vectors.

        Args:
            a: ``(N,)`` confidence values in ``[0, 1]``.
            b: ``(M,)`` confidence values in ``[0, 1]``.

        Returns:
            ``(N, M)`` kernel matrix.
        """
        diff = torch.abs(a.unsqueeze(1) - b.unsqueeze(0))  # (N, M)
        if self.kernel == "laplace":
            return self._laplace_kernel(diff)
        return self._rbf_kernel(diff)

    def _laplace_kernel(self, diff: Tensor) -> Tensor:
        """Laplace (exponential) kernel: k(a,b) = exp(-|a-b| / σ).

        Args:
            diff: ``(N, M)`` pairwise absolute differences.

        Returns:
            ``(N, M)`` kernel values in ``(0, 1]``.
        """
        return torch.exp(-diff / self.sigma)

    def _rbf_kernel(self, diff: Tensor) -> Tensor:
        """RBF (Gaussian) kernel: k(a,b) = exp(-|a-b|² / (2σ²)).

        Args:
            diff: ``(N, M)`` pairwise absolute differences.

        Returns:
            ``(N, M)`` kernel values in ``(0, 1]``.
        """
        return torch.exp(-(diff**2) / (2.0 * self.sigma**2))

    def extra_repr(self) -> str:
        return f"kernel={self.kernel!r}, sigma={self.sigma}"
