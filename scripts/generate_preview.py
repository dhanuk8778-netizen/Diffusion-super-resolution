"""Writes assets/domain_a_preview.png and domain_b_preview.png -- HR/LR-upsampled
pairs for each synthetic domain, for visual sanity checking."""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.synthetic_images import SyntheticSRDataset
from src.utils import tensor_to_uint8_image


def main():
    os.makedirs("assets", exist_ok=True)
    for domain in ["a", "b"]:
        ds = SyntheticSRDataset(num_samples=4, hr_size=96, scale=4, domain=domain, seed=7)
        rows = []
        for i in range(4):
            hr, lr_up, _ = ds[i]
            rows.append(np.concatenate([tensor_to_uint8_image(hr), tensor_to_uint8_image(lr_up)], axis=1))
        grid = np.concatenate(rows, axis=0)
        Image.fromarray(grid).save(f"assets/domain_{domain}_preview.png")
    print("Saved assets/domain_a_preview.png and domain_b_preview.png")


if __name__ == "__main__":
    main()
