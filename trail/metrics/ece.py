"""Expected Calibration Error (ECE) with equal-width confidence bins.

Reference: Guo et al., "On Calibration of Modern Neural Networks", ICML 2017.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Default number of bins used throughout the paper
DEFAULT_ECE_BINS: int = 15


@dataclass
class ECEResult:
    """Full output of :class:`ExpectedCalibrationError`.

    Attributes:
        ece:        Scalar ECE value in ``[0, 1]``.
        bin_accs:   ``(n_bins,)`` mean accuracy per bin.
        bin_confs:  ``(n_bins,)`` mean confidence per bin.
        bin_counts: ``(n_bins,)`` number of samples per bin.
    """

    ece: float
    bin_accs: np.ndarray
    bin_confs: np.ndarray
    bin_counts: np.ndarray


class ExpectedCalibrationError:
    """Expected Calibration Error with equal-width confidence bins.

    .. math::

        \\text{ECE} = \\sum_{m=1}^M \\frac{|B_m|}{N}
            \\left|\\operatorname{acc}(B_m) - \\operatorname{conf}(B_m)\\right|

    where :math:`B_m` is the set of predictions with confidence in
    :math:`((m-1)/M,\\, m/M]`.

    Implemented in NumPy so ECE can be computed from saved prediction
    files without loading any model.

    Args:
        n_bins: Number of equal-width confidence bins. Default 15.

    Example::
        ece_metric = ExpectedCalibrationError(n_bins=15)
        result = ece_metric(confidences, correctness)
        print(f"ECE = {result.ece:.4f}")
    """

    def __init__(self, n_bins: int = DEFAULT_ECE_BINS) -> None:
        if n_bins < 1:
            raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
        self.n_bins = n_bins

    def __call__(
        self,
        confidences: np.ndarray,
        correctness: np.ndarray,
    ) -> ECEResult:
        """Compute ECE.

        Args:
            confidences: ``(N,)`` float array of max predicted probabilities
                in ``[0, 1]``.
            correctness: ``(N,)`` binary integer or float array where 1.0
                means the prediction was correct.

        Returns:
            An :class:`ECEResult` with the scalar ECE and per-bin statistics.

        Raises:
            ValueError: If arrays have incompatible shapes or values outside
                valid ranges.
        """
        confidences = np.asarray(confidences, dtype=np.float64)
        correctness = np.asarray(correctness, dtype=np.float64)

        if confidences.ndim != 1:
            raise ValueError(f"confidences must be 1-D, got shape {confidences.shape}.")
        if correctness.shape != confidences.shape:
            raise ValueError(
                f"confidences and correctness must have the same shape; "
                f"got {confidences.shape} vs {correctness.shape}."
            )
        if np.any(confidences < 0.0) or np.any(confidences > 1.0):
            raise ValueError("All confidence values must be in [0, 1].")

        n = len(confidences)
        bin_edges = np.linspace(0.0, 1.0, self.n_bins + 1)

        bin_accs = np.zeros(self.n_bins, dtype=np.float64)
        bin_confs = np.zeros(self.n_bins, dtype=np.float64)
        bin_counts = np.zeros(self.n_bins, dtype=np.int64)

        for m in range(self.n_bins):
            lo = bin_edges[m]
            hi = bin_edges[m + 1]
            # Include right edge only for the last bin to capture conf == 1.0
            if m < self.n_bins - 1:
                mask = (confidences > lo) & (confidences <= hi)
            else:
                mask = (confidences > lo) & (confidences <= hi)
                # Also catch conf == 0.0 in the first bin
                if m == 0:
                    mask = (confidences >= lo) & (confidences <= hi)

            count = int(mask.sum())
            bin_counts[m] = count
            if count > 0:
                bin_accs[m] = correctness[mask].mean()
                bin_confs[m] = confidences[mask].mean()

        # ECE = Σ_m (|B_m| / N) * |acc(B_m) - conf(B_m)|
        weights = bin_counts / n
        ece = float(np.sum(weights * np.abs(bin_accs - bin_confs)))

        return ECEResult(
            ece=ece,
            bin_accs=bin_accs,
            bin_confs=bin_confs,
            bin_counts=bin_counts,
        )
