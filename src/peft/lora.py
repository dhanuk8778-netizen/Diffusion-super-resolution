"""
LoRA (Hu et al., 2021) for both nn.Linear and nn.Conv2d, since the
denoising U-Net (src/models/unet_denoiser.py) is almost entirely
convolutional -- unlike a transformer, where LoRA on the attention/MLP
Linear layers covers most of the parameters, an image diffusion U-Net
needs LoRA on its conv layers to meaningfully adapt.

Conv2d LoRA decomposes a (out_ch, in_ch, k, k) weight update into a
low-rank pair: a (r, in_ch, k, k) "down" conv followed by a (out_ch, r,
1, 1) "up" conv (point-wise) -- the standard scheme used by e.g.
Kohya-ss's Stable Diffusion LoRA trainer. This keeps the spatial kernel
in the down-projection (where the rank bottleneck doesn't have to
sacrifice spatial context) and does the channel mixing back up to
out_ch as a cheap 1x1 conv.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return base_out + self.scaling * delta

    def num_trainable_params(self) -> int:
        return self.lora_A.numel() + self.lora_B.numel()


class LoRAConv2d(nn.Module):
    def __init__(self, base: nn.Conv2d, r: int = 4, alpha: int = 8, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r

        self.down = nn.Conv2d(
            base.in_channels, r, kernel_size=base.kernel_size, stride=base.stride,
            padding=base.padding, bias=False,
        )
        self.up = nn.Conv2d(r, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)  # zero-init -> adapter starts as a no-op, matching LoRALinear
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = self.up(self.down(self.dropout(x)))
        return base_out + self.scaling * delta

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in (self.down.weight, self.up.weight))


def apply_lora_to_unet(
    model: nn.Module, linear_r: int = 8, conv_r: int = 4, alpha_mult: int = 2,
    skip_substrings: tuple[str, ...] = ("time_mlp", "in_conv", "out_conv"),
) -> nn.Module:
    """Freezes the whole model, then wraps every Linear and Conv2d layer
    (except the timestep-embedding MLP and the very first/last
    input/output convs, which change the model's fundamental input/output
    interface rather than its "style" -- conventional practice is to leave
    these frozen/unadapted) with a LoRA adapter.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    def _recurse(module: nn.Module, prefix: str = ""):
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            if any(sub in full_name for sub in skip_substrings):
                continue
            if isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, r=linear_r, alpha=linear_r * alpha_mult))
            elif isinstance(child, nn.Conv2d) and child.kernel_size != (1, 1):
                # skip 1x1 convs (e.g. attention qkv/proj, residual skip
                # connections) -- their "spatial" rank bottleneck offers no
                # benefit over a plain Linear-equivalent LoRA and 1x1 convs
                # are cheap enough to just leave frozen or handled via the
                # attention layer's own logic if ever extended
                setattr(module, name, LoRAConv2d(child, r=conv_r, alpha=conv_r * alpha_mult))
            else:
                _recurse(child, full_name)

    _recurse(model)
    return model


def count_trainable_params(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
