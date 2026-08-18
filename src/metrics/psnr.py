"""Standard Peak Signal-to-Noise Ratio, computed on images in [-1, 1]
(this project's tensor convention throughout) -- max_val=2.0 accordingly."""
from __future__ import annotations

import torch


def psnr(img1: torch.Tensor, img2: torch.Tensor, max_val: float = 2.0) -> float:
    mse = torch.mean((img1 - img2) ** 2).clamp(min=1e-10)
    return float(10 * torch.log10(max_val ** 2 / mse))


def batch_psnr(img1: torch.Tensor, img2: torch.Tensor, max_val: float = 2.0) -> float:
    """Per-image PSNR averaged over a batch (matches how PSNR is usually
    reported -- averaging per-image dB values, not pooling MSE first)."""
    vals = []
    for i in range(img1.shape[0]):
        vals.append(psnr(img1[i], img2[i], max_val))
    return sum(vals) / len(vals)
