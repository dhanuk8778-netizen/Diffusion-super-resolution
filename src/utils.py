from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(obj: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


@contextmanager
def timer(name: str = "block"):
    start = time.perf_counter()
    yield
    print(f"[{name}] {time.perf_counter() - start:.2f}s")


def tensor_to_uint8_image(t: torch.Tensor) -> np.ndarray:
    """(C,H,W) tensor in [-1,1] -> (H,W,C) uint8 array."""
    img = ((t.detach().cpu().clamp(-1, 1) + 1) / 2 * 255).byte().numpy()
    return img.transpose(1, 2, 0)
