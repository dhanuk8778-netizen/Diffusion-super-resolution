import torch

from src.diffusion.ddpm_sampler import ddpm_sample
from src.diffusion.dpm_solver import dpmpp_2m_karras_sample
from src.diffusion.schedule import VPSchedule, get_karras_sigmas
from src.models.unet_denoiser import ConditionalUNet


def test_schedule_alphas_cumprod_monotonically_decreasing():
    sched = VPSchedule(num_train_steps=100)
    diffs = sched.alphas_cumprod[1:] - sched.alphas_cumprod[:-1]
    assert (diffs <= 0).all()


def test_schedule_q_sample_shape():
    sched = VPSchedule(num_train_steps=100)
    z0 = torch.randn(2, 4, 8, 8)
    t = torch.tensor([0, 50])
    noise = torch.randn_like(z0)
    z_t = sched.q_sample(z0, t, noise)
    assert z_t.shape == z0.shape


def test_schedule_q_sample_at_t0_close_to_z0():
    """At t=0, alpha_bar ~ 1-beta_start, so z_0 should be very close to
    the clean z0 (minimal noise injected)."""
    sched = VPSchedule(num_train_steps=100, beta_start=1e-4, beta_end=2e-2)
    z0 = torch.randn(1, 4, 8, 8)
    noise = torch.randn_like(z0)
    z_t = sched.q_sample(z0, torch.tensor([0]), noise)
    assert torch.allclose(z_t, z0, atol=0.05)


def test_sigma_t_roundtrip_monotonic():
    sched = VPSchedule(num_train_steps=200)
    # sigma(t) should be monotonically increasing; sigma_to_t should invert it
    t_recovered_low = sched.sigma_to_t(sched.sigma_min())
    t_recovered_high = sched.sigma_to_t(sched.sigma_max())
    assert t_recovered_low < t_recovered_high


def test_karras_sigmas_decreasing_and_terminal_zero():
    sigmas = get_karras_sigmas(10, sigma_min=0.01, sigma_max=10.0)
    assert len(sigmas) == 11  # num_steps + terminal zero
    assert sigmas[-1].item() == 0.0
    diffs = sigmas[1:-1] - sigmas[:-2]
    assert (diffs <= 1e-6).all()  # monotonically non-increasing (excluding terminal 0)


def test_ddpm_sampler_output_shape_and_finite():
    unet = ConditionalUNet(latent_channels=4, base=8, time_dim=32)
    sched = VPSchedule(num_train_steps=50)
    cond = torch.randn(1, 4, 8, 8)
    out = ddpm_sample(unet, cond, sched, num_steps=10)
    assert out.shape == cond.shape
    assert torch.isfinite(out).all()


def test_dpmpp_sampler_output_shape_and_finite():
    unet = ConditionalUNet(latent_channels=4, base=8, time_dim=32)
    sched = VPSchedule(num_train_steps=50)
    cond = torch.randn(1, 4, 8, 8)
    out = dpmpp_2m_karras_sample(unet, cond, sched, num_steps=8)
    assert out.shape == cond.shape
    assert torch.isfinite(out).all()


def test_dpmpp_sampler_fewer_steps_still_finite():
    """Even at very few steps (aggressive pruning), output must stay
    numerically finite -- a regression this project's undertrained-T=1000
    debugging episode specifically flagged as a real failure mode."""
    unet = ConditionalUNet(latent_channels=4, base=8, time_dim=32)
    sched = VPSchedule(num_train_steps=50)
    cond = torch.randn(1, 4, 8, 8)
    for steps in [3, 5, 8, 15]:
        out = dpmpp_2m_karras_sample(unet, cond, sched, num_steps=steps)
        assert torch.isfinite(out).all(), f"non-finite output at {steps} steps"
