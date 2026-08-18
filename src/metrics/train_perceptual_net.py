"""
Trains PerceptualFeatureNet's backbone via a simple pretext task
(classify which of the two synthetic texture domains an image patch came
from) purely to get non-random, texture-sensitive conv features before
freezing it as the LPIPS-proxy backbone -- see perceptual.py's docstring
for why this stands in for an ImageNet-pretrained backbone.

Usage:
    python -m src.metrics.train_perceptual_net --epochs 5
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../..")

from src.data.synthetic_images import SyntheticSRDataset
from src.metrics.perceptual import PerceptualFeatureNet


class DomainClassificationDataset(Dataset):
    def __init__(self, num_per_domain: int, size: int, seed: int):
        self.a = SyntheticSRDataset(num_per_domain, hr_size=size, domain="a", seed=seed)
        self.b = SyntheticSRDataset(num_per_domain, hr_size=size, domain="b", seed=seed + 1)

    def __len__(self):
        return len(self.a) + len(self.b)

    def __getitem__(self, idx):
        if idx < len(self.a):
            hr, _, _ = self.a[idx]
            label = 0.0
        else:
            hr, _, _ = self.b[idx - len(self.a)]
            label = 1.0
        return hr, torch.tensor(label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--num-per-domain", type=int, default=150)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out", type=str, default="checkpoints/perceptual_net.pt")
    args = parser.parse_args()

    torch.manual_seed(0)
    ds = DomainClassificationDataset(args.num_per_domain, args.size, seed=1)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    net = PerceptualFeatureNet(base=32)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)

    net.train()
    for epoch in range(1, args.epochs + 1):
        total_loss, correct, n = 0.0, 0, 0
        for imgs, labels in loader:
            optimizer.zero_grad()
            logits = net(imgs)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += ((logits > 0).float() == labels).sum().item()
            n += labels.numel()
        print(f"epoch {epoch:02d} | loss {total_loss/len(loader):.4f} | acc {correct/n:.3f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(net.state_dict(), args.out)
    print(f"Saved perceptual net to {args.out}")


if __name__ == "__main__":
    main()
