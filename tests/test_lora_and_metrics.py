import torch
import torch.nn as nn

from src.metrics.perceptual import PerceptualFeatureNet, lpips_proxy
from src.metrics.psnr import psnr
from src.models.unet_denoiser import ConditionalUNet
from src.peft.lora import LoRAConv2d, LoRALinear, apply_lora_to_unet, count_trainable_params


def test_lora_linear_noop_at_init():
    base = nn.Linear(8, 4)
    lora = LoRALinear(base, r=2, alpha=4)
    x = torch.randn(3, 8)
    assert torch.allclose(lora(x), base(x), atol=1e-6)


def test_lora_conv2d_noop_at_init():
    base = nn.Conv2d(4, 8, 3, padding=1)
    lora = LoRAConv2d(base, r=2, alpha=4)
    x = torch.randn(2, 4, 16, 16)
    assert torch.allclose(lora(x), base(x), atol=1e-5)


def test_lora_conv2d_output_shape_matches_base():
    base = nn.Conv2d(4, 8, 3, stride=1, padding=1)
    lora = LoRAConv2d(base, r=2, alpha=4)
    x = torch.randn(2, 4, 16, 16)
    assert lora(x).shape == base(x).shape


def test_apply_lora_to_unet_reduces_trainable_fraction():
    unet = ConditionalUNet(latent_channels=4, base=16, time_dim=32)
    apply_lora_to_unet(unet, linear_r=4, conv_r=2)
    trainable, total = count_trainable_params(unet)
    assert 0 < trainable < total
    assert trainable / total < 0.5  # LoRA should be a small fraction of total params


def test_apply_lora_to_unet_still_runs_forward():
    unet = ConditionalUNet(latent_channels=4, base=16, time_dim=32)
    apply_lora_to_unet(unet, linear_r=4, conv_r=2)
    z_t = torch.randn(1, 4, 16, 16)
    cond = torch.randn(1, 4, 16, 16)
    t = torch.tensor([50])
    out = unet(z_t, cond, t)
    assert out.shape == z_t.shape
    assert torch.isfinite(out).all()


def test_apply_lora_skips_time_mlp_and_io_convs():
    unet = ConditionalUNet(latent_channels=4, base=16, time_dim=32)
    apply_lora_to_unet(unet, linear_r=4, conv_r=2)
    assert isinstance(unet.time_mlp.net[0], nn.Linear)  # untouched, not wrapped
    assert isinstance(unet.in_conv, nn.Conv2d)
    assert isinstance(unet.out_conv, nn.Conv2d)


def test_psnr_zero_for_identical_images():
    img = torch.randn(3, 16, 16)
    p = psnr(img, img)
    assert p > 80  # near-infinite for identical images (clamped by epsilon)


def test_psnr_decreases_with_more_noise():
    img = torch.zeros(3, 16, 16)
    small_noise = img + torch.randn(3, 16, 16) * 0.01
    big_noise = img + torch.randn(3, 16, 16) * 0.5
    assert psnr(small_noise, img) > psnr(big_noise, img)


def test_lpips_proxy_zero_for_identical_images():
    net = PerceptualFeatureNet(base=8)
    img = torch.randn(1, 3, 32, 32)
    dist = lpips_proxy(net, img, img)
    assert torch.allclose(dist, torch.zeros_like(dist), atol=1e-5)


def test_lpips_proxy_positive_for_different_images():
    net = PerceptualFeatureNet(base=8)
    img1 = torch.randn(1, 3, 32, 32)
    img2 = torch.randn(1, 3, 32, 32)
    dist = lpips_proxy(net, img1, img2)
    assert (dist > 0).all()
