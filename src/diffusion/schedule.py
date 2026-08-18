"""
Standard variance-preserving (VP) DDPM noise schedule (Ho et al., 2020),
used for training, plus the machinery needed to convert between this
schedule's discrete-timestep parameterization and the continuous
noise-level ("sigma") parameterization that Karras et al. (2022) and the
DPM-Solver family (Lu et al., 2022) use for fast sampling.

Relationship (standard, e.g. Karras et al. Appendix B): for VP sample
z_t = sqrt(alpha_bar_t) * z0 + sqrt(1 - alpha_bar_t) * eps, define
    sigma(t) = sqrt(1 - alpha_bar_t) / sqrt(alpha_bar_t)
Then x_sigma := z_t / sqrt(alpha_bar_t) = z0 + sigma(t) * eps -- exactly
the EDM/Karras "signal + sigma*noise" form. sigma(t) is monotonically
increasing in t, so it's invertible via 1-D interpolation over a
precomputed table -- that's what `sigma_to_t` below does, letting a
sampler pick any continuous noise level (e.g. a Karras-spaced schedule)
and look up the (interpolated) timestep to condition the network on,
without needing a closed-form inverse of the beta schedule.
"""
from __future__ import annotations

import numpy as np
import torch


class VPSchedule:
    def __init__(self, num_train_steps: int = 1000, beta_start: float = 1e-4, beta_end: float = 2e-2):
        self.num_train_steps = num_train_steps
        betas = torch.linspace(beta_start, beta_end, num_train_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - alphas_cumprod)

        # sigma(t) lookup table for sigma <-> t conversion (see module docstring)
        self.sigma_table = (self.sqrt_one_minus_alphas_cumprod / self.sqrt_alphas_cumprod).numpy()
        self.t_table = np.arange(num_train_steps, dtype=np.float64)

    def q_sample(self, z0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Forward diffusion: sample z_t given clean z0 and integer timesteps t."""
        sqrt_ab = self.sqrt_alphas_cumprod.to(z0.device)[t].view(-1, 1, 1, 1)
        sqrt_1m_ab = self.sqrt_one_minus_alphas_cumprod.to(z0.device)[t].view(-1, 1, 1, 1)
        return sqrt_ab * z0 + sqrt_1m_ab * noise

    def alpha_bar_from_sigma(self, sigma: torch.Tensor) -> torch.Tensor:
        return 1.0 / (1.0 + sigma ** 2)

    def sigma_to_t(self, sigma: float) -> float:
        """Interpolated inverse of sigma(t); sigma_table is monotonically
        increasing in t so np.interp (which assumes increasing xp) applies
        directly."""
        return float(np.interp(sigma, self.sigma_table, self.t_table))

    def sigma_min(self) -> float:
        return float(self.sigma_table[1])   # avoid sigma(0) == 0 (degenerate)

    def sigma_max(self) -> float:
        return float(self.sigma_table[-1])


def get_karras_sigmas(num_steps: int, sigma_min: float, sigma_max: float, rho: float = 7.0) -> torch.Tensor:
    """Karras et al. (2022) noise-level schedule: spaces sigmas so that
    consecutive noise levels are closer together near sigma_min (where
    fine detail is resolved and errors are costliest) than near sigma_max
    -- empirically the schedule behind most "fast, few-step, high-quality"
    diffusion samplers, including the DPM++ 2M Karras combination this
    project uses.
    """
    ramp = torch.linspace(0, 1, num_steps)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return torch.cat([sigmas, torch.zeros(1)])  # append terminal sigma=0
