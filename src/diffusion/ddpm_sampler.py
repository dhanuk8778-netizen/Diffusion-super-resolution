"""
Standard ancestral DDPM sampler (Ho et al., 2020): iterates every training
timestep from T-1 down to 0, at each step predicting noise, estimating x0,
and sampling from the exact posterior q(z_{t-1} | z_t, z0). This is the
"full-quality, slow" reference this project measures the DPM++ 2M Karras
fast sampler against -- correct by construction (it's the same reverse
process the model was trained to invert), but expensive: one network
forward pass per training timestep (typically hundreds to a thousand).
"""
from __future__ import annotations

import torch

from src.diffusion.schedule import VPSchedule


@torch.no_grad()
def ddpm_sample(model, cond_latent: torch.Tensor, schedule: VPSchedule, num_steps: int | None = None, device=None) -> torch.Tensor:
    device = device or cond_latent.device
    B, C, H, W = cond_latent.shape
    num_steps = num_steps or schedule.num_train_steps

    z = torch.randn(B, C, H, W, device=device)
    betas = schedule.betas.to(device)
    alphas_cumprod = schedule.alphas_cumprod.to(device)
    alphas = 1 - betas

    timesteps = torch.linspace(schedule.num_train_steps - 1, 0, num_steps, dtype=torch.long, device=device)

    for i, t in enumerate(timesteps):
        t_batch = t.expand(B)
        eps_pred = model(z, cond_latent, t_batch)

        ab_t = alphas_cumprod[t]
        a_t = alphas[t]
        b_t = betas[t]

        x0_pred = (z - torch.sqrt(1 - ab_t) * eps_pred) / torch.sqrt(ab_t)
        x0_pred = x0_pred.clamp(-3, 3)

        if i == len(timesteps) - 1:
            z = x0_pred
        else:
            t_prev = timesteps[i + 1]
            ab_prev = alphas_cumprod[t_prev]
            mean = (torch.sqrt(ab_prev) * b_t / (1 - ab_t)) * x0_pred + \
                   (torch.sqrt(a_t) * (1 - ab_prev) / (1 - ab_t)) * z
            var = b_t * (1 - ab_prev) / (1 - ab_t)
            noise = torch.randn_like(z) if t_prev > 0 else torch.zeros_like(z)
            z = mean + torch.sqrt(var.clamp(min=1e-20)) * noise

    return z
