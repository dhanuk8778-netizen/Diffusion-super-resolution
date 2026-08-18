"""
Synthetic photographic-texture image generator, standing in for DIV2K.

DIV2K (Agustsson & Timofte, 2017) is ~4.7GB of copyrighted photographs
distributed under its own license and requires downloading from a host
this environment has no network access to (no huggingface/dataset-hosting
domains are reachable here -- see README "Why synthetic data"). To keep
this project fully offline and reproducible while still exercising every
part of a real SR pipeline (degradation, VAE compression, conditional
diffusion, LoRA domain adaptation), this module procedurally generates two
distinct texture *domains*:

  - DOMAIN_A ("base"): smooth gradients, soft blobs, simple geometric
    shapes -- what the base latent diffusion model is pretrained on.
  - DOMAIN_B ("photo-like", stands in for DIV2K): higher-frequency mixed
    texture -- overlapping oriented sinusoidal gratings, colored noise
    bands, and sharper edges -- meant to have different local-statistics
    than domain A, so LoRA fine-tuning on it is a genuine (if synthetic)
    domain-adaptation exercise rather than fine-tuning on more of the same
    distribution the base model already saw.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset


def _domain_a_image(size: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth multi-blob gradients -- 3-channel, values in [0, 1]."""
    img = np.zeros((3, size, size), dtype=np.float32)
    num_blobs = rng.integers(3, 7)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    for _ in range(num_blobs):
        cx, cy = rng.uniform(0, size, size=2)
        sigma = rng.uniform(size * 0.1, size * 0.35)
        color = rng.uniform(0.15, 1.0, size=3)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        for c in range(3):
            img[c] += blob * color[c]
    img = img / max(img.max(), 1e-6)
    return np.clip(img, 0, 1)


def _domain_b_image(size: int, rng: np.random.Generator) -> np.ndarray:
    """Mixed oriented-grating + filtered-noise texture -- higher spatial
    frequency content than domain A, closer to real photographic texture
    statistics (edges, repeated structure) than smooth blobs are."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    img = np.zeros((3, size, size), dtype=np.float32)

    num_gratings = rng.integers(2, 5)
    for _ in range(num_gratings):
        theta = rng.uniform(0, np.pi)
        freq = rng.uniform(0.05, 0.25)
        phase = rng.uniform(0, 2 * np.pi)
        grating = np.sin((xx * np.cos(theta) + yy * np.sin(theta)) * freq + phase)
        color = rng.uniform(0.2, 1.0, size=3)
        amp = rng.uniform(0.2, 0.5)
        for c in range(3):
            img[c] += amp * grating * color[c]

    noise = rng.normal(size=(3, size, size)).astype(np.float32)
    for c in range(3):
        noise[c] = gaussian_filter(noise[c], sigma=rng.uniform(1.0, 3.0))
    img += 0.5 * noise

    img = (img - img.min()) / max(img.max() - img.min(), 1e-6)
    return np.clip(img, 0, 1)


class SyntheticSRDataset(Dataset):
    """Yields (hr_image, lr_image_bicubic_upsampled) pairs, both at
    `hr_size`, plus the raw low-res tensor at `hr_size // scale` -- the
    conditioning signal for the diffusion model is the bicubic-upsampled
    LR image (standard SR3-style conditioning: upsample first so
    spatial dims match the HR latent, let the network add detail)."""

    def __init__(self, num_samples: int, hr_size: int = 96, scale: int = 4, domain: str = "a", seed: int = 0):
        assert domain in ("a", "b")
        assert hr_size % scale == 0
        self.num_samples = num_samples
        self.hr_size = hr_size
        self.scale = scale
        self.domain = domain
        self.seed = seed

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed * 1_000_003 + idx)
        gen_fn = _domain_a_image if self.domain == "a" else _domain_b_image
        hr = gen_fn(self.hr_size, rng)  # (3, H, W) in [0,1]

        hr_t = torch.from_numpy(hr).float()
        lr_size = self.hr_size // self.scale
        # degrade: average-pool downsample (approximates anti-aliased
        # bicubic downscale) then nearest/bilinear upsample back for conditioning
        lr_small = torch.nn.functional.avg_pool2d(hr_t.unsqueeze(0), kernel_size=self.scale).squeeze(0)
        lr_upsampled = torch.nn.functional.interpolate(
            lr_small.unsqueeze(0), size=(self.hr_size, self.hr_size), mode="bicubic", align_corners=False
        ).squeeze(0).clamp(0, 1)

        hr_t = hr_t * 2 - 1          # scale to [-1, 1] for the VAE/diffusion model
        lr_upsampled = lr_upsampled * 2 - 1
        return hr_t, lr_upsampled, lr_small
