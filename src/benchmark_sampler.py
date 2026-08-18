"""
Benchmarks the DPM++ 2M Karras fast sampler across a range of step counts
against the full DDPM ancestral baseline, measuring wall-clock inference
time and the LPIPS-proxy delta relative to a high-step-count reference --
the evidence behind "accelerated inference via DPM++ 2M Karras, pruning
steps to N with minimal quality delta."

Usage:
    python -m src.benchmark_sampler --config configs/lora_config.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

from src.data.synthetic_images import SyntheticSRDataset
from src.diffusion.ddpm_sampler import ddpm_sample
from src.diffusion.dpm_solver import dpmpp_2m_karras_sample
from src.diffusion.schedule import VPSchedule
from src.metrics.perceptual import PerceptualFeatureNet, batch_lpips_proxy
from src.metrics.psnr import psnr
from src.models.unet_denoiser import ConditionalUNet
from src.models.vae import VAE
from src.utils import save_json, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/lora_config.yaml")
    parser.add_argument("--vae-path", type=str, default="checkpoints/vae.pt")
    parser.add_argument("--unet-path", type=str, default="checkpoints/unet_base.pt")
    parser.add_argument("--perceptual-net", type=str, default="checkpoints/perceptual_net.pt")
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--reference-steps", type=int, default=200, help="full-length DDPM steps, used as the quality reference")
    parser.add_argument("--fast-steps", type=int, nargs="+", default=[5, 10, 15, 25, 40])
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    set_seed(2024)
    device = torch.device("cpu")

    vae = VAE(base=cfg["vae"]["base"], latent_channels=cfg["vae"]["latent_channels"], latent_scale=cfg["vae"]["latent_scale"]).to(device)
    vae.load_state_dict(torch.load(args.vae_path, map_location=device))
    vae.eval()

    unet = ConditionalUNet(latent_channels=cfg["vae"]["latent_channels"], base=cfg["model"]["base"], time_dim=cfg["model"]["time_dim"]).to(device)
    unet.load_state_dict(torch.load(args.unet_path, map_location=device))
    unet.eval()

    perceptual_net = PerceptualFeatureNet(base=32)
    perceptual_net.load_state_dict(torch.load(args.perceptual_net, map_location=device))
    perceptual_net.eval()

    schedule = VPSchedule(num_train_steps=cfg["diffusion"]["num_train_steps"])
    ds = SyntheticSRDataset(args.num_samples, hr_size=cfg["data"]["image_size"], scale=cfg["data"]["scale"], domain="a", seed=13579)

    cond_latents, hrs = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            hr, lr_up, _ = ds[i]
            cond_latents.append(vae.encode(lr_up.unsqueeze(0), sample=False))
            hrs.append(hr)

    @torch.no_grad()
    def run_config(sampler_name: str, num_steps: int):
        t0 = time.perf_counter()
        srs = []
        for cond in cond_latents:
            if sampler_name == "ddpm":
                z = ddpm_sample(unet, cond, schedule, num_steps=num_steps)
            else:
                z = dpmpp_2m_karras_sample(unet, cond, schedule, num_steps=num_steps)
            srs.append(vae.decode(z).squeeze(0))
        elapsed = time.perf_counter() - t0
        return srs, elapsed / len(cond_latents)

    print(f"Computing reference (DDPM, {args.reference_steps} steps)...")
    ref_srs, ref_time = run_config("ddpm", args.reference_steps)
    ref_psnr = sum(psnr(sr, hr) for sr, hr in zip(ref_srs, hrs)) / len(hrs)
    print(f"  reference: {ref_time*1000:.1f}ms/sample, PSNR={ref_psnr:.2f}dB")

    results = {"reference": {"sampler": "ddpm", "num_steps": args.reference_steps, "time_per_sample_ms": ref_time * 1000, "psnr_db": ref_psnr}}
    rows = []
    for steps in args.fast_steps:
        print(f"Computing DPM++ 2M Karras ({steps} steps)...")
        srs, t = run_config("dpmpp", steps)
        p = sum(psnr(sr, hr) for sr, hr in zip(srs, hrs)) / len(hrs)
        lpips_delta = sum(batch_lpips_proxy(perceptual_net, sr.unsqueeze(0), ref_sr.unsqueeze(0)) for sr, ref_sr in zip(srs, ref_srs)) / len(srs)
        speedup = ref_time / t
        row = {
            "num_steps": steps, "time_per_sample_ms": t * 1000, "speedup_vs_reference": speedup,
            "psnr_db": p, "lpips_proxy_delta_vs_reference": lpips_delta,
        }
        rows.append(row)
        print(f"  {steps:3d} steps | {t*1000:6.1f}ms/sample | {speedup:5.2f}x speedup | PSNR={p:.2f}dB | LPIPS-delta-vs-ref={lpips_delta:.4f}")

    results["dpmpp_2m_karras"] = rows
    os.makedirs("results", exist_ok=True)
    save_json(results, "results/sampler_benchmark.json")
    print("\nSaved results to results/sampler_benchmark.json")


if __name__ == "__main__":
    main()
