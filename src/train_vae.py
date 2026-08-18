"""
Trains the VAE that compresses images into the latent space the diffusion
model operates in. Trained once on a mix of both synthetic domains (the
VAE's job is just faithful compression/reconstruction, not modeling
either domain's specific distribution -- that's the diffusion model's
job) so both the base-model pretraining and the LoRA fine-tuning stage
share one fixed latent space.

Usage:
    python -m src.train_vae --config configs/vae_config.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

from src.data.synthetic_images import SyntheticSRDataset
from src.models.vae import VAE, kl_divergence
from src.utils import save_json, set_seed, timer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/vae_config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["seed"])
    device = torch.device("cpu")

    ds_a = SyntheticSRDataset(cfg["data"]["num_samples"] // 2, hr_size=cfg["data"]["image_size"], domain="a", seed=cfg["seed"])
    ds_b = SyntheticSRDataset(cfg["data"]["num_samples"] // 2, hr_size=cfg["data"]["image_size"], domain="b", seed=cfg["seed"] + 1)
    ds = ConcatDataset([ds_a, ds_b])
    loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True, drop_last=True)

    vae = VAE(base=cfg["model"]["base"], latent_channels=cfg["model"]["latent_channels"], latent_scale=cfg["model"]["latent_scale"]).to(device)
    print(f"VAE params: {vae.num_parameters():,}")
    optimizer = torch.optim.AdamW(vae.parameters(), lr=cfg["train"]["lr"])

    kl_weight = cfg["train"]["kl_weight"]
    history = []
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        total_recon, total_kl = 0.0, 0.0
        for hr, _, _ in loader:
            hr = hr.to(device)
            recon, mean, logvar = vae(hr)
            recon_loss = F.mse_loss(recon, hr)
            kl_loss = kl_divergence(mean, logvar)
            loss = recon_loss + kl_weight * kl_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_recon += recon_loss.item()
            total_kl += kl_loss.item()

        avg_recon = total_recon / len(loader)
        avg_kl = total_kl / len(loader)
        print(f"epoch {epoch:02d} | recon_mse {avg_recon:.4f} | kl {avg_kl:.4f}")
        history.append({"epoch": epoch, "recon_mse": avg_recon, "kl": avg_kl})

    os.makedirs(cfg["output"]["checkpoint_dir"], exist_ok=True)
    torch.save(vae.state_dict(), os.path.join(cfg["output"]["checkpoint_dir"], "vae.pt"))
    save_json({"config": cfg, "history": history}, os.path.join(cfg["output"]["results_dir"], "vae_train.json"))
    print(f"Saved VAE checkpoint to {cfg['output']['checkpoint_dir']}/vae.pt")


if __name__ == "__main__":
    main()
