"""
Conditional denoising U-Net operating in the VAE's latent space.

Conditioning follows the SR3 / latent-SR recipe (Saharia et al., 2021,
"Image Super-Resolution via Iterative Refinement", adapted to latent
space the way Rombach et al. 2022's LDM adapts DDPM to latents): the
bicubic-upsampled LR image is encoded through the same VAE and
concatenated channel-wise with the noisy latent at every denoising step,
so the network always has direct access to the low-frequency content it
needs to preserve and only has to hallucinate the missing high-frequency
detail. Timestep conditioning uses standard sinusoidal embeddings (as in
DDPM/Stable Diffusion) injected via FiLM-style scale-shift into each
residual block.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=timesteps.device).float() / half)
    args = timesteps.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class TimeMLP(nn.Module):
    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))

    def forward(self, t_emb):
        return self.net(t_emb)


class ResBlock(nn.Module):
    """Conv residual block with FiLM-style (scale, shift) timestep conditioning."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_proj(t_emb)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    """Plain single-head spatial self-attention, used only at the
    lowest-resolution bottleneck stage (standard practice -- attention at
    full resolution is prohibitively expensive, but the bottleneck is
    small enough that global context there is cheap and useful)."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -0.5

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=1)
        q = q.reshape(B, C, H * W).permute(0, 2, 1)
        k = k.reshape(B, C, H * W)
        v = v.reshape(B, C, H * W).permute(0, 2, 1)
        attn = torch.softmax(q @ k * self.scale, dim=-1)
        out = (attn @ v).permute(0, 2, 1).reshape(B, C, H, W)
        return x + self.proj(out)


class Down(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Up(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return self.op(x)


class ConditionalUNet(nn.Module):
    """
    Input:  noisy latent z_t (latent_channels) concatenated with the
            conditioning latent (encoded upsampled-LR image, also
            latent_channels) -> 2*latent_channels input channels.
    Output: predicted noise, latent_channels channels.
    """

    def __init__(self, latent_channels: int = 4, base: int = 64, time_dim: int = 256):
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = TimeMLP(time_dim, time_dim)

        in_ch = latent_channels * 2  # noisy latent + conditioning latent

        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)

        self.down1 = ResBlock(base, base, time_dim)
        self.down1b = ResBlock(base, base, time_dim)
        self.downsample1 = Down(base)

        self.down2 = ResBlock(base, base * 2, time_dim)
        self.down2b = ResBlock(base * 2, base * 2, time_dim)
        self.downsample2 = Down(base * 2)

        self.mid1 = ResBlock(base * 2, base * 4, time_dim)
        self.mid_attn = SelfAttention2d(base * 4)
        self.mid2 = ResBlock(base * 4, base * 2, time_dim)

        self.upsample2 = Up(base * 2)
        self.up2 = ResBlock(base * 2 + base * 2, base * 2, time_dim)
        self.up2b = ResBlock(base * 2, base, time_dim)

        self.upsample1 = Up(base)
        self.up1 = ResBlock(base + base, base, time_dim)
        self.up1b = ResBlock(base, base, time_dim)

        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, latent_channels, 3, padding=1)

    def forward(self, z_t: torch.Tensor, cond_latent: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(sinusoidal_embedding(t, self.time_dim))

        x = torch.cat([z_t, cond_latent], dim=1)
        x = self.in_conv(x)

        h1 = self.down1(x, t_emb)
        h1 = self.down1b(h1, t_emb)
        x = self.downsample1(h1)

        h2 = self.down2(x, t_emb)
        h2 = self.down2b(h2, t_emb)
        x = self.downsample2(h2)

        x = self.mid1(x, t_emb)
        x = self.mid_attn(x)
        x = self.mid2(x, t_emb)

        x = self.upsample2(x)
        x = self.up2(torch.cat([x, h2], dim=1), t_emb)
        x = self.up2b(x, t_emb)

        x = self.upsample1(x)
        x = self.up1(torch.cat([x, h1], dim=1), t_emb)
        x = self.up1b(x, t_emb)

        return self.out_conv(F.silu(self.out_norm(x)))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
