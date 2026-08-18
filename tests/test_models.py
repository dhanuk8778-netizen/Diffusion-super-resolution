import torch

from src.models.unet_denoiser import ConditionalUNet
from src.models.vae import VAE, kl_divergence


def test_vae_reconstruction_shape():
    vae = VAE(base=8, latent_channels=4, latent_scale=0.4)
    x = torch.randn(2, 3, 32, 32)
    recon, mean, logvar = vae(x)
    assert recon.shape == x.shape
    assert mean.shape == (2, 4, 8, 8)  # 32 / 4 = 8 (two stride-2 downsamples)


def test_vae_encode_decode_roundtrip_shape():
    vae = VAE(base=8, latent_channels=4, latent_scale=0.4)
    x = torch.randn(1, 3, 32, 32)
    z = vae.encode(x, sample=False)
    recon = vae.decode(z)
    assert recon.shape == x.shape


def test_vae_output_bounded():
    vae = VAE(base=8, latent_channels=4)
    x = torch.randn(1, 3, 32, 32) * 5  # extreme input
    recon, _, _ = vae(x)
    assert recon.max() <= 1.0 and recon.min() >= -1.0  # tanh output


def test_kl_divergence_zero_for_standard_normal():
    mean = torch.zeros(4, 4, 8, 8)
    logvar = torch.zeros(4, 4, 8, 8)  # var=1 -> standard normal
    kl = kl_divergence(mean, logvar)
    assert abs(kl.item()) < 1e-6


def test_kl_divergence_positive_for_nonstandard():
    mean = torch.ones(4, 4, 8, 8) * 2
    logvar = torch.zeros(4, 4, 8, 8)
    kl = kl_divergence(mean, logvar)
    assert kl.item() > 0


def test_unet_output_shape():
    unet = ConditionalUNet(latent_channels=4, base=16, time_dim=32)
    z_t = torch.randn(2, 4, 16, 16)
    cond = torch.randn(2, 4, 16, 16)
    t = torch.randint(0, 200, (2,))
    out = unet(z_t, cond, t)
    assert out.shape == z_t.shape


def test_unet_handles_different_timesteps_per_batch_item():
    unet = ConditionalUNet(latent_channels=4, base=16, time_dim=32)
    z_t = torch.randn(3, 4, 16, 16)
    cond = torch.randn(3, 4, 16, 16)
    t = torch.tensor([0, 100, 199])
    out = unet(z_t, cond, t)
    assert out.shape == z_t.shape
    assert not torch.isnan(out).any()


def test_unet_gradient_flow():
    unet = ConditionalUNet(latent_channels=4, base=16, time_dim=32)
    z_t = torch.randn(2, 4, 16, 16, requires_grad=True)
    cond = torch.randn(2, 4, 16, 16)
    t = torch.randint(0, 200, (2,))
    out = unet(z_t, cond, t)
    out.sum().backward()
    assert z_t.grad is not None
    assert not torch.isnan(z_t.grad).any()
