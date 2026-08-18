"""
LPIPS-*proxy* perceptual distance.

Real LPIPS (Zhang et al., 2018, "The Unreasonable Effectiveness of Deep
Features as a Perceptual Metric") uses an ImageNet-pretrained AlexNet/VGG
backbone plus small linear-calibration weights fit to the BAPPS
human-perceptual-judgment dataset -- both the pretrained ImageNet weights
and BAPPS require downloading from hosts (e.g. download.pytorch.org,
huggingface.co) that are not reachable from this offline environment (see
README "Why a perceptual proxy, not real LPIPS").

This module implements the same *mechanism* LPIPS uses -- extract
multi-layer conv features, unit-normalize each spatial feature vector,
take the squared difference, average spatially and across layers -- but
with a small CNN trained from scratch in this repo (self-supervised: a
domain-classification pretext task over this project's two synthetic
texture domains, `src/data/synthetic_images.py`) standing in for the
ImageNet backbone. It captures the same qualitative property real LPIPS
is used for here (penalizing perceptually-relevant texture/edge
differences more than raw pixel MSE does, and disagreeing with PSNR often
enough to make a perception-distortion tradeoff plot meaningful) without
claiming to BE the calibrated, human-validated metric from the paper.
Absolute values are therefore only meaningful *within this repo* (for
comparing sampler/LoRA configs against each other), not against numbers
reported elsewhere in the literature using real LPIPS.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PerceptualFeatureNet(nn.Module):
    """Small multi-scale conv feature extractor. Trained via
    `train_perceptual_net.py` on a domain-classification pretext task
    before being used (frozen) as the LPIPS-proxy backbone -- an untrained
    (random-weight) CNN also produces *somewhat* useful features for this
    purpose (a well-known, slightly surprising property of conv nets), but
    a briefly-trained one is a stronger backbone and only costs a couple
    of minutes on this project's synthetic data.
    """

    def __init__(self, base: int = 32):
        super().__init__()
        self.stage1 = nn.Sequential(nn.Conv2d(3, base, 3, padding=1), nn.ReLU(), nn.Conv2d(base, base, 3, padding=1), nn.ReLU())
        self.pool1 = nn.MaxPool2d(2)
        self.stage2 = nn.Sequential(nn.Conv2d(base, base * 2, 3, padding=1), nn.ReLU(), nn.Conv2d(base * 2, base * 2, 3, padding=1), nn.ReLU())
        self.pool2 = nn.MaxPool2d(2)
        self.stage3 = nn.Sequential(nn.Conv2d(base * 2, base * 4, 3, padding=1), nn.ReLU())
        self.classifier_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(base * 4, 1))

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        f1 = self.stage1(x)
        f2 = self.stage2(self.pool1(f1))
        f3 = self.stage3(self.pool2(f2))
        return [f1, f2, f3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pretext-task forward pass (binary domain classification logit) -- only used during training."""
        f1, f2, f3 = self.features(x)
        return self.classifier_head(f3).squeeze(-1)


def _normalize_features(f: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    norm = torch.sqrt((f ** 2).sum(dim=1, keepdim=True)).clamp(min=eps)
    return f / norm


def lpips_proxy(net: PerceptualFeatureNet, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """Both images in [-1, 1], shape (B, 3, H, W). Returns (B,) distances."""
    net.eval()
    with torch.no_grad():
        feats1 = net.features(img1)
        feats2 = net.features(img2)
        total = torch.zeros(img1.shape[0], device=img1.device)
        for f1, f2 in zip(feats1, feats2):
            f1n, f2n = _normalize_features(f1), _normalize_features(f2)
            diff = (f1n - f2n) ** 2
            total = total + diff.mean(dim=[1, 2, 3])
        return total / len(feats1)


def batch_lpips_proxy(net: PerceptualFeatureNet, img1: torch.Tensor, img2: torch.Tensor) -> float:
    return float(lpips_proxy(net, img1, img2).mean())
