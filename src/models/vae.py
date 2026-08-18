"""
Lightweight VAE (Kingma & Welling, 2013) used purely as the latent-space
compressor for the diffusion model -- the same role the VAE plays in
Stable Diffusion / Latent Diffusion Models (Rombach et al., 2022): run the
expensive iterative denoising in a smaller, learned latent space instead
of full pixel space, then decode once at the end.

4x spatial downsampling (2 stride-2 conv blocks), matching this project's
4x super-resolution factor conveniently (though the two are conceptually
independent -- VAE compression and SR upscaling factor don't have to
match).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(8, channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.block(x)


class Encoder(nn.Module):
    def __init__(self, in_channels: int = 3, base: int = 32, latent_channels: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base, 3, padding=1),
            ResBlock(base),
            nn.Conv2d(base, base * 2, 4, stride=2, padding=1),  # /2
            ResBlock(base * 2),
            nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1),  # /4
            ResBlock(base * 4),
            nn.GroupNorm(8, base * 4), nn.SiLU(),
        )
        self.to_mean = nn.Conv2d(base * 4, latent_channels, 3, padding=1)
        self.to_logvar = nn.Conv2d(base * 4, latent_channels, 3, padding=1)

    def forward(self, x):
        h = self.net(x)
        return self.to_mean(h), self.to_logvar(h)


class Decoder(nn.Module):
    def __init__(self, out_channels: int = 3, base: int = 32, latent_channels: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(latent_channels, base * 4, 3, padding=1),
            ResBlock(base * 4),
            nn.GroupNorm(8, base * 4), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),  # x2 -- avoids ConvTranspose2d checkerboard artifacts
            nn.Conv2d(base * 4, base * 2, 3, padding=1),
            ResBlock(base * 2),
            nn.GroupNorm(8, base * 2), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),  # x2 -- total x4
            nn.Conv2d(base * 2, base, 3, padding=1),
            ResBlock(base),
            nn.GroupNorm(8, base), nn.SiLU(),
            nn.Conv2d(base, out_channels, 3, padding=1),
        )

    def forward(self, z):
        return torch.tanh(self.net(z))


class VAE(nn.Module):
    def __init__(self, in_channels: int = 3, base: int = 32, latent_channels: int = 4, latent_scale: float = 0.4):
        super().__init__()
        self.encoder = Encoder(in_channels, base, latent_channels)
        self.decoder = Decoder(in_channels, base, latent_channels)
        # Empirically-set scale so latents have roughly unit variance before
        # entering the diffusion model -- standard LDM practice (Stable
        # Diffusion uses a similar fixed scale factor of ~0.18-0.2 for its
        # VAE), keeps the noise schedule's SNR calibration meaningful.
        self.latent_scale = latent_scale
        self.latent_channels = latent_channels

    def encode(self, x: torch.Tensor, sample: bool = True) -> torch.Tensor:
        mean, logvar = self.encoder(x)
        if sample:
            std = torch.exp(0.5 * logvar)
            z = mean + std * torch.randn_like(std)
        else:
            z = mean
        return z * self.latent_scale

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z / self.latent_scale)

    def forward(self, x: torch.Tensor):
        mean, logvar = self.encoder(x)
        std = torch.exp(0.5 * logvar)
        z = mean + std * torch.randn_like(std)
        recon = self.decoder(z)
        return recon, mean, logvar

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def kl_divergence(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.mean(mean.pow(2) + logvar.exp() - 1 - logvar)
