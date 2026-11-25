
# MSML 612
# Author: Taner Bulbul
# AI usage: Used GitHub Copilot to help with Python syntax and graphs.
"""Shared image-quality metrics for Step 2 and later evaluations.

The functions here expect RGB images with height-width-channel shape and
floating-point pixel values in ``[0, 1]``. ``image_metrics`` validates that
the target and prediction have matching RGB shapes, clips predictions to
the valid image range, and returns per-image PSNR (pixel-error fidelity in
decibels; higher is better) and SSIM (similarity of local structure,
brightness, and contrast; closer to 1 is better).
The explicit ``data_range=1.0`` keeps the metric calculations consistent
with the tensor/image normalization used by the model code.

``summarize_metrics`` aggregates those per-image results into a mean and
population standard deviation for each metric, allowing methods to be
compared across the same validation or test images.

"""

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def image_metrics(target, prediction):
    """Return PSNR and SSIM for two HxWx3 arrays in [0, 1]."""
    target = np.asarray(target, dtype=np.float32)
    prediction = np.clip(np.asarray(prediction, dtype=np.float32), 0.0, 1.0)
    if target.shape != prediction.shape:
        raise ValueError(
            f"Target and prediction shapes differ: {target.shape} != {prediction.shape}"
        )
    if target.ndim != 3 or target.shape[-1] != 3:
        raise ValueError(f"Expected RGB HxWx3 images, got shape {target.shape}")

    return {
        "psnr": float(
            peak_signal_noise_ratio(target, prediction, data_range=1.0)
        ),
        "ssim": float(
            structural_similarity(
                target, prediction, data_range=1.0, channel_axis=-1
            )
        ),
    }


class LPIPSMetric:
    """AlexNet LPIPS for RGB images in [0, 1]; lower is better."""

    def __init__(self, device):
        import lpips

        self.device = device
        self.model = lpips.LPIPS(net="alex").to(device).eval()

    def __call__(self, target, prediction):
        import torch

        target = np.asarray(target, dtype=np.float32)
        prediction = np.clip(np.asarray(prediction, dtype=np.float32), 0.0, 1.0)
        if target.shape != prediction.shape or target.ndim != 3 or target.shape[-1] != 3:
            raise ValueError(f"Expected matching RGB HxWx3 images, got {target.shape} and {prediction.shape}")
        target_tensor = torch.from_numpy(target).permute(2, 0, 1).unsqueeze(0).to(self.device)
        prediction_tensor = torch.from_numpy(prediction).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return float(self.model(target_tensor, prediction_tensor, normalize=True).item())


def summarize_metrics(rows, metrics=("psnr", "ssim")):
    """Return mean and population standard deviation for the requested metrics."""
    if not rows:
        raise ValueError("Cannot summarize an empty set of metric rows")
    result = {}
    for metric in metrics:
        values = np.asarray([row[metric] for row in rows], dtype=np.float64)
        result[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
        }
    return result
