"""
Evaluates PSNR and the LPIPS-proxy perceptual metric across three
super-resolution configurations on held-out domain B ("DIV2K-proxy")
samples: plain bicubic upsampling, the base diffusion model applied
zero-shot (no domain B fine-tuning), and the LoRA-adapted model -- the
comparison this project's perception-distortion tradeoff claim rests on.

Usage:
    python -m src.evaluate_sr --config configs/lora_config.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

from src.data.synthetic_images import SyntheticSRDataset
from src.diffusion.ddpm_sampler import ddpm_sample
from src.diffusion.schedule import VPSchedule
from src.metrics.perceptual import PerceptualFeatureNet, batch_lpips_proxy
from src.metrics.psnr import psnr
from src.models.unet_denoiser import ConditionalUNet
from src.models.vae import VAE
from src.peft.lora import apply_lora_to_unet
from src.utils import save_json, set_seed


def evaluate_config(name, sr_fn, dataset, perceptual_net) -> dict:
    psnrs, lpips_vals = [], []
    for i in range(len(dataset)):
        hr, lr_up, _ = dataset[i]
        sr = sr_fn(hr, lr_up)
        psnrs.append(psnr(sr, hr))
        lpips_vals.append(batch_lpips_proxy(perceptual_net, sr.unsqueeze(0), hr.unsqueeze(0)))
    return {
        "name": name,
        "mean_psnr_db": sum(psnrs) / len(psnrs),
        "mean_lpips_proxy": sum(lpips_vals) / len(lpips_vals),
        "num_samples": len(dataset),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/lora_config.yaml")
    parser.add_argument("--vae-path", type=str, default="checkpoints/vae.pt")
    parser.add_argument("--base-unet", type=str, default="checkpoints/unet_base.pt")
    parser.add_argument("--lora-unet", type=str, default="checkpoints/unet_lora_domainB.pt")
    parser.add_argument("--perceptual-net", type=str, default="checkpoints/perceptual_net.pt")
    parser.add_argument("--num-eval-samples", type=int, default=15)
    parser.add_argument("--sampling-steps", type=int, default=200)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    set_seed(999)
    device = torch.device("cpu")

    vae = VAE(base=cfg["vae"]["base"], latent_channels=cfg["vae"]["latent_channels"], latent_scale=cfg["vae"]["latent_scale"]).to(device)
    vae.load_state_dict(torch.load(args.vae_path, map_location=device))
    vae.eval()

    unet_base = ConditionalUNet(latent_channels=cfg["vae"]["latent_channels"], base=cfg["model"]["base"], time_dim=cfg["model"]["time_dim"]).to(device)
    unet_base.load_state_dict(torch.load(args.base_unet, map_location=device))
    unet_base.eval()

    unet_lora = ConditionalUNet(latent_channels=cfg["vae"]["latent_channels"], base=cfg["model"]["base"], time_dim=cfg["model"]["time_dim"]).to(device)
    apply_lora_to_unet(unet_lora, linear_r=cfg["lora"]["linear_r"], conv_r=cfg["lora"]["conv_r"], alpha_mult=cfg["lora"]["alpha_mult"])
    unet_lora.load_state_dict(torch.load(args.lora_unet, map_location=device))
    unet_lora.eval()

    perceptual_net = PerceptualFeatureNet(base=32)
    perceptual_net.load_state_dict(torch.load(args.perceptual_net, map_location=device))
    perceptual_net.eval()

    schedule = VPSchedule(num_train_steps=cfg["diffusion"]["num_train_steps"])
    # held-out domain B samples: disjoint seed from LoRA training data
    ds = SyntheticSRDataset(args.num_eval_samples, hr_size=cfg["data"]["image_size"], scale=cfg["data"]["scale"], domain="b", seed=8888)

    def bicubic_fn(hr, lr_up):
        return lr_up

    @torch.no_grad()
    def base_fn(hr, lr_up):
        cond = vae.encode(lr_up.unsqueeze(0), sample=False)
        z = ddpm_sample(unet_base, cond, schedule, num_steps=args.sampling_steps)
        return vae.decode(z).squeeze(0)

    @torch.no_grad()
    def lora_fn(hr, lr_up):
        cond = vae.encode(lr_up.unsqueeze(0), sample=False)
        z = ddpm_sample(unet_lora, cond, schedule, num_steps=args.sampling_steps)
        return vae.decode(z).squeeze(0)

    results = {}
    for name, fn in [("bicubic", bicubic_fn), ("base_zero_shot", base_fn), ("lora_finetuned", lora_fn)]:
        print(f"Evaluating {name}...")
        results[name] = evaluate_config(name, fn, ds, perceptual_net)
        print(f"  PSNR={results[name]['mean_psnr_db']:.2f}dB  LPIPS-proxy={results[name]['mean_lpips_proxy']:.4f}")

    print("\n=== Perception-distortion tradeoff summary ===")
    for name, r in results.items():
        print(f"{name:16s} | PSNR={r['mean_psnr_db']:6.2f}dB | LPIPS-proxy={r['mean_lpips_proxy']:.4f}")

    os.makedirs("results", exist_ok=True)
    save_json(results, "results/sr_evaluation.json")
    print("\nSaved results to results/sr_evaluation.json")


if __name__ == "__main__":
    main()
