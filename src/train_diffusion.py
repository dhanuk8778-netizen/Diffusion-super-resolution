"""
Pretrains the base conditional latent diffusion SR model on domain A
(smooth synthetic textures) -- standing in for a broad, general-purpose
pretraining corpus. `src/finetune_lora.py` then adapts this frozen base
model to domain B (the higher-frequency "DIV2K-like" domain) via LoRA,
mirroring the resume's "fine-tuned via LoRA on DIV2K data" workflow.

Trains the standard DDPM noise-prediction objective (Ho et al., 2020) in
the VAE's latent space, with the LR-conditioning latent concatenated onto
the noisy latent at every step (see unet_denoiser.py's docstring).

Usage:
    python -m src.train_diffusion --config configs/diffusion_config.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

from src.data.synthetic_images import SyntheticSRDataset
from src.diffusion.schedule import VPSchedule
from src.models.unet_denoiser import ConditionalUNet
from src.models.vae import VAE
from src.utils import save_json, set_seed, timer


def train_diffusion(cfg: dict, domain: str, vae_path: str, out_checkpoint: str, out_results: str, init_from: str | None = None):
    device = torch.device("cpu")
    set_seed(cfg["seed"])

    vae = VAE(base=cfg["vae"]["base"], latent_channels=cfg["vae"]["latent_channels"], latent_scale=cfg["vae"]["latent_scale"]).to(device)
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    ds = SyntheticSRDataset(cfg["data"]["num_samples"], hr_size=cfg["data"]["image_size"], scale=cfg["data"]["scale"], domain=domain, seed=cfg["seed"])
    loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True, drop_last=True)

    unet = ConditionalUNet(latent_channels=cfg["vae"]["latent_channels"], base=cfg["model"]["base"], time_dim=cfg["model"]["time_dim"]).to(device)
    if init_from:
        unet.load_state_dict(torch.load(init_from, map_location=device))
        print(f"Initialized U-Net from {init_from}")
    print(f"U-Net params: {unet.num_parameters():,}")

    schedule = VPSchedule(num_train_steps=cfg["diffusion"]["num_train_steps"])
    optimizer = torch.optim.AdamW(unet.parameters(), lr=cfg["train"]["lr"])

    history = []
    unet.train()
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        total_loss = 0.0
        for hr, lr_up, _ in loader:
            hr, lr_up = hr.to(device), lr_up.to(device)
            with torch.no_grad():
                z0 = vae.encode(hr, sample=False)
                cond_latent = vae.encode(lr_up, sample=False)

            t = torch.randint(0, schedule.num_train_steps, (z0.shape[0],), device=device)
            noise = torch.randn_like(z0)
            z_t = schedule.q_sample(z0, t, noise)

            eps_pred = unet(z_t, cond_latent, t)
            loss = F.mse_loss(eps_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg = total_loss / len(loader)
        print(f"epoch {epoch:02d} | noise_mse {avg:.4f}")
        history.append({"epoch": epoch, "noise_mse": avg})

    os.makedirs(os.path.dirname(out_checkpoint), exist_ok=True)
    torch.save(unet.state_dict(), out_checkpoint)
    save_json({"config": cfg, "domain": domain, "history": history}, out_results)
    print(f"Saved U-Net checkpoint to {out_checkpoint}")
    return unet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/diffusion_config.yaml")
    parser.add_argument("--domain", type=str, default="a")
    parser.add_argument("--vae-path", type=str, default="checkpoints/vae.pt")
    parser.add_argument("--out", type=str, default="checkpoints/unet_base.pt")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    with timer("diffusion pretraining"):
        train_diffusion(cfg, args.domain, args.vae_path, args.out, os.path.join(cfg["output"]["results_dir"], "diffusion_pretrain.json"))


if __name__ == "__main__":
    main()
