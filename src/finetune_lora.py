"""
LoRA fine-tunes the frozen base diffusion model (pretrained on domain A)
onto domain B -- the higher-frequency, more photo-like synthetic texture
domain standing in for DIV2K (see src/data/synthetic_images.py's
docstring for why DIV2K itself isn't used). Mirrors the resume's "fine-
tuned via LoRA on DIV2K data": adapt a pretrained latent diffusion SR
model to a specific target data distribution via parameter-efficient
fine-tuning rather than retraining from scratch.

Usage:
    python -m src.finetune_lora --config configs/lora_config.yaml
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
from src.peft.lora import apply_lora_to_unet, count_trainable_params
from src.utils import save_json, set_seed, timer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/lora_config.yaml")
    parser.add_argument("--base-unet", type=str, default="checkpoints/unet_base.pt")
    parser.add_argument("--vae-path", type=str, default="checkpoints/vae.pt")
    parser.add_argument("--out", type=str, default="checkpoints/unet_lora_domainB.pt")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["seed"])
    device = torch.device("cpu")

    vae = VAE(base=cfg["vae"]["base"], latent_channels=cfg["vae"]["latent_channels"], latent_scale=cfg["vae"]["latent_scale"]).to(device)
    vae.load_state_dict(torch.load(args.vae_path, map_location=device))
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    unet = ConditionalUNet(latent_channels=cfg["vae"]["latent_channels"], base=cfg["model"]["base"], time_dim=cfg["model"]["time_dim"]).to(device)
    unet.load_state_dict(torch.load(args.base_unet, map_location=device))

    apply_lora_to_unet(unet, linear_r=cfg["lora"]["linear_r"], conv_r=cfg["lora"]["conv_r"], alpha_mult=cfg["lora"]["alpha_mult"])
    trainable, total = count_trainable_params(unet)
    print(f"Trainable (LoRA) params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    ds = SyntheticSRDataset(cfg["data"]["num_samples"], hr_size=cfg["data"]["image_size"], scale=cfg["data"]["scale"], domain="b", seed=cfg["seed"])
    loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True, drop_last=True)

    schedule = VPSchedule(num_train_steps=cfg["diffusion"]["num_train_steps"])
    optimizer = torch.optim.AdamW([p for p in unet.parameters() if p.requires_grad], lr=cfg["train"]["lr"])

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

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(unet.state_dict(), args.out)  # saves full state dict (base + adapters) for simplicity;
    # a production setup would save only the LoRA A/B matrices (a few % of this file size) -- see README.
    save_json(
        {"config": cfg, "history": history, "trainable_params": trainable, "total_params": total},
        os.path.join(cfg["output"]["results_dir"], "lora_finetune.json"),
    )
    print(f"Saved LoRA-adapted U-Net to {args.out}")


if __name__ == "__main__":
    main()
