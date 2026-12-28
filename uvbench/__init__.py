"""uvbench — a small, dependency-light benchmark kit for underwater image enhancement.

Everything here is deliberately minimal: pure NumPy / scikit-image / OpenCV,
no deep-learning framework required to run the reference baselines or the metrics.

Modules
-------
metrics   : PSNR / SSIM (full-reference) + UIQM / UCIQE (no-reference)
dataset   : UIEB pair loader (raw-890 / reference-890 / challenging-60)
enhance   : 4 training-free baselines (identity / clahe / uwb / udcp)
evaluate  : CLI — evaluate a prediction folder, or run a built-in baseline on UIEB
"""

__version__ = "0.3.0"

from .metrics import psnr, ssim, uiqm, uciqe  # noqa: F401

__all__ = ["psnr", "ssim", "uiqm", "uciqe", "__version__"]
