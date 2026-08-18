"""
DPM-Solver++ 2M (Lu et al., 2022) combined with the Karras et al. (2022)
sigma schedule for step spacing -- the "DPM++ 2M Karras" sampler this
project uses to cut inference from hundreds of steps down to ~15-20 with
minimal quality loss.

Where the DDPM ancestral sampler (ddpm_sampler.py) treats denoising as a
stochastic Markov chain and needs to visit most/all training timesteps to
match the process it was trained under, DPM-Solver++ instead treats
denoising as solving an ODE (the "probability flow ODE" of the diffusion
process) and applies a proper multistep numerical integrator (2nd-order,
i.e. "2M") to it -- which is *accurate* with far fewer, larger steps,
exactly the way a good ODE solver needs fewer steps than Euler's method to
hit the same accuracy. This is the standard reference algorithm (matching
the widely-used k-diffusion / Stable-Diffusion-WebUI implementation),
adapted here to call this project's VP-trained noise-prediction U-Net via
the sigma<->t conversion in schedule.py.
"""
from __future__ import annotations

import torch

from src.diffusion.schedule import VPSchedule, get_karras_sigmas


def _denoised_x0(model, x_sigma: torch.Tensor, sigma: float, cond_latent: torch.Tensor, schedule: VPSchedule) -> torch.Tensor:
    """Converts an EDM-parameterized noisy sample (x_sigma = x0 + sigma*eps)
    into a denoised x0 estimate, by mapping to this project's VP-trained
    network's input convention (see schedule.py docstring for the sigma(t)
    relationship this conversion relies on)."""
    device = x_sigma.device
    ab = schedule.alpha_bar_from_sigma(torch.tensor(sigma, device=device))
    z_t = torch.sqrt(ab) * x_sigma
    t_continuous = schedule.sigma_to_t(sigma)
    t_batch = torch.full((x_sigma.shape[0],), t_continuous, device=device)
    eps_pred = model(z_t, cond_latent, t_batch)
    x0_pred = x_sigma - sigma * eps_pred
    return x0_pred.clamp(-3, 3)


@torch.no_grad()
def dpmpp_2m_karras_sample(
    model, cond_latent: torch.Tensor, schedule: VPSchedule, num_steps: int = 15, device=None,
) -> torch.Tensor:
    """DPM-Solver++ 2M with Karras-spaced sigmas. `num_steps` is the exact
    number of network forward passes used (unlike the DDPM sampler, there
    is no separate "respacing" concept -- every entry in the Karras
    schedule gets one model call)."""
    device = device or cond_latent.device
    B, C, H, W = cond_latent.shape

    sigmas = get_karras_sigmas(num_steps, schedule.sigma_min(), schedule.sigma_max()).to(device)
    x = torch.randn(B, C, H, W, device=device) * sigmas[0]

    sigma_fn = lambda t: t.neg().exp()
    t_fn = lambda sigma: sigma.log().neg()

    old_denoised = None
    old_h = None
    for i in range(len(sigmas) - 1):
        sigma_i = sigmas[i].item()
        denoised = _denoised_x0(model, x, sigma_i, cond_latent, schedule)

        t_cur = t_fn(sigmas[i])
        t_next = t_fn(sigmas[i + 1])
        h = t_next - t_cur

        if old_denoised is None or sigmas[i + 1].item() == 0:
            x = (sigma_fn(t_next) / sigma_fn(t_cur)) * x - (-h).expm1() * denoised
        else:
            r = old_h / h
            denoised_d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
            x = (sigma_fn(t_next) / sigma_fn(t_cur)) * x - (-h).expm1() * denoised_d

        old_denoised = denoised
        old_h = h

    return x
