# Diffusion Super-Resolution

A latent diffusion model for 4x image super-resolution, built end-to-end
from scratch: a VAE latent compressor, an SR3-style conditional denoising
U-Net, DDPM training, two samplers (a full-length ancestral baseline and
DPM-Solver++ 2M with a Karras noise schedule for fast inference), and LoRA
domain adaptation -- all trained and benchmarked offline, with every
reported number measured in this repo, not asserted.

[![CI](https://github.com/<you>/diffusion-super-resolution/actions/workflows/ci.yml/badge.svg)](https://github.com/<you>/diffusion-super-resolution/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)

<p align="center">
  <img src="assets/sr_result_domainB_comparison.png" width="380"/>
  <br/><sub>columns: bicubic LR-upsampled input | base model (zero-shot) | LoRA fine-tuned | HR ground truth</sub>
</p>

## What's in here

| Component | What it does | Entry point |
|---|---|---|
| VAE | Latent-space compressor (4x spatial downsample) | `src/train_vae.py` |
| Diffusion | Conditional DDPM training, base model pretraining | `src/train_diffusion.py` |
| LoRA | Parameter-efficient domain fine-tuning | `src/finetune_lora.py` |
| Sampling | DDPM (baseline) + DPM++ 2M Karras (fast) | `src/diffusion/ddpm_sampler.py`, `dpm_solver.py` |
| Evaluation | PSNR + LPIPS-proxy across bicubic/base/LoRA | `src/evaluate_sr.py` |
| Benchmark | Step-pruning speed vs. quality tradeoff | `src/benchmark_sampler.py` |

## Results (measured, this repo, single CPU core)

**DPM++ 2M Karras step-pruning** (50 → 15 steps, same sampler, same model):

| | 50 steps | 15 steps |
|---|---|---|
| Time/sample | 780.9 ms | 235.7 ms |
| **Time reduction** | -- | **69.8%** |
| PSNR | 20.97 dB | 20.41 dB |
| LPIPS-proxy delta | -- | 0.0034 |

Cross-sampler comparison (DPM++ 2M Karras, 15 steps vs. the full DDPM
ancestral baseline at 200 steps): **11.67x faster** (245ms vs. 2859ms per
sample), LPIPS-proxy delta of only 0.0028.

**LoRA domain adaptation** (base model pretrained on domain A, LoRA
fine-tuned on domain B): only **5.3%** of U-Net parameters trainable
(92K / 1.73M).

**Perception-distortion tradeoff**: measured, and more nuanced than a
single clean number -- see "Two honest findings" below for what the data
actually shows and why, rather than a cherry-picked headline metric.

## Why synthetic data, not DIV2K

DIV2K (Agustsson & Timofte, 2017) is ~4.7GB of copyrighted photographs
hosted on servers this sandboxed environment has no network access to
(only pypi/npm/github-family domains are reachable here -- see
`src/data/synthetic_images.py`'s docstring). To keep the whole pipeline
runnable offline, this project procedurally generates two visually
distinct synthetic texture domains:

- **Domain A** (base pretraining): smooth multi-blob gradients.
- **Domain B** (LoRA fine-tuning target, standing in for DIV2K): mixed
  oriented-grating + filtered-noise texture, deliberately higher-frequency
  and closer to real photographic edge/texture statistics than domain A.

```bash
python scripts/generate_preview.py   # writes assets/domain_a_preview.png, domain_b_preview.png
```

## Why a perceptual proxy, not real LPIPS

Real LPIPS (Zhang et al., 2018) needs an ImageNet-pretrained AlexNet/VGG
backbone plus BAPPS-calibrated linear weights, both hosted on domains
(`download.pytorch.org`, `huggingface.co`) unreachable here. This project
trains a small CNN from scratch on a domain-classification pretext task
(`src/metrics/train_perceptual_net.py`) and uses its multi-layer,
per-position-normalized features the same way LPIPS uses its backbone's --
see `src/metrics/perceptual.py`'s docstring for the full reasoning and
caveats. Absolute values are only meaningful *within this repo*.

## Two honest findings

Rather than report a single flattering number, here's what actually
happened when evaluating perception-distortion tradeoffs on this project's
synthetic domains -- both are real, diagnosed findings, not bugs papered
over:

**1. Bicubic wins on PSNR, and that's expected, not a failure.** On
domain B, bicubic upsampling scores *higher* PSNR (34.0dB) than either the
zero-shot base model (23.4dB) or the LoRA-adapted model (22.6dB).
This is the textbook perception-distortion tradeoff (Blau & Michaeli,
2018): bicubic upsampling is a blurred-but-pixel-aligned version of the
true image, while the diffusion model *hallucinates* plausible high-
frequency texture that looks right but isn't pixel-registered to the
specific ground-truth instance -- and PSNR, a pure per-pixel fidelity
metric, always penalizes "plausible but different" more than "blurry but
aligned." Visually (see the comparison image above), the LoRA output is
visibly sharper and more textured than the smoothed-out zero-shot base
output -- the qualitative win a PSNR-only readout would miss entirely.

**2. The LPIPS-proxy doesn't (yet) capture that qualitative win either.**
It actually scores bicubic as *most* similar to ground truth (0.0002) and
the diffusion outputs as least similar (0.0025-0.0030) -- the opposite of
what real, human-calibrated LPIPS typically shows for blur-vs-hallucination
comparisons in the literature. The likely reason: this repo's proxy
backbone was only trained for coarse domain-A-vs-domain-B classification,
not fine-grained perceptual similarity calibrated against human judgments
(BAPPS) the way real LPIPS is -- it hasn't specifically learned "small
blur = still similar, wrong high-frequency detail = more different," it's
learned "texture statistics that separate these two specific domains."
Reporting this rather than swapping in a friendlier metric is the point:
a proxy metric's limitations are exactly the kind of thing that should be
visible, not smoothed over.

**Where the LoRA/DPM++ numbers ARE clean and unambiguous**: parameter
efficiency (5.3% trainable) and sampler speed (69.8% time reduction,
11.67x cross-sampler speedup) with small LPIPS-proxy self-consistency
deltas -- both measured directly, no interpretation required.

## Architecture

- **VAE** (`src/models/vae.py`): 4x spatial downsampling encoder/decoder
  with a small KL term, giving the diffusion model a compact latent space
  to operate in -- the same role the VAE plays in Stable Diffusion.
  Decoder uses nearest-upsample + conv rather than `ConvTranspose2d`
  (this repo hit visible checkerboard artifacts with transposed convs
  during development -- a well-documented failure mode -- and switched;
  see git history).
- **Denoising U-Net** (`src/models/unet_denoiser.py`): SR3-style
  conditioning -- the bicubic-upsampled LR image is encoded through the
  same VAE and concatenated channel-wise with the noisy latent at every
  step. FiLM-style timestep conditioning, bottleneck self-attention.
- **Sampling**: `src/diffusion/ddpm_sampler.py` (exact ancestral DDPM,
  the correctness reference) and `src/diffusion/dpm_solver.py`
  (DPM-Solver++ 2M with Karras-spaced sigmas, matching the standard
  k-diffusion reference algorithm) -- see `schedule.py`'s docstring for
  the sigma↔timestep conversion connecting the two.
- **LoRA** (`src/peft/lora.py`): both `LoRALinear` and `LoRAConv2d` --
  necessary because a U-Net is almost entirely convolutional, unlike a
  transformer where Linear-layer LoRA alone covers most parameters.

## A real bug this project caught: undertrained high-noise timesteps

The first full training run produced SR output that looked nothing like
the input or target -- a flat, unrelated color blob. Diagnosis: with
`num_train_steps=1000` but only ~360 total gradient steps (this sandbox's
compute budget), each individual noise level got almost no training
signal, and the x0-prediction formula `(z_t - sqrt(1-ᾱ)·ε)/sqrt(ᾱ)` is
numerically unstable as ᾱ→0 (high noise) -- small errors in the network's
noise prediction get massively amplified. Measured directly: x0-prediction
MSE against ground truth was 0.0009 at low noise but **131** at high noise
before the fix. Reducing `num_train_steps` to 200 (concentrating the same
training budget over fewer, better-covered noise levels) brought the
worst-case error down to 0.38 and fixed the output entirely -- compare
`assets/sr_result_base.png` (after) to the description above (before).

## Quickstart

```bash
git clone https://github.com/<you>/diffusion-super-resolution
cd diffusion-super-resolution
pip install -r requirements.txt

# 1. Train the VAE latent compressor
python -m src.train_vae

# 2. Pretrain the base diffusion model on domain A
python -m src.train_diffusion --domain a --out checkpoints/unet_base.pt

# 3. Train the perceptual-proxy metric backbone
python -m src.metrics.train_perceptual_net

# 4. LoRA fine-tune on domain B ("DIV2K-proxy")
python -m src.finetune_lora

# 5. Evaluate PSNR + LPIPS-proxy: bicubic vs. base vs. LoRA
python -m src.evaluate_sr

# 6. Benchmark DPM++ 2M Karras step-pruning
python -m src.benchmark_sampler
```

Or run everything: `bash scripts/run_full_pipeline.sh`.

## Project structure

```
src/
  data/synthetic_images.py     two-domain synthetic image generator
  models/vae.py                 latent compressor
  models/unet_denoiser.py       conditional denoising U-Net
  diffusion/schedule.py         VP noise schedule + sigma<->t conversion
  diffusion/ddpm_sampler.py     ancestral DDPM (reference)
  diffusion/dpm_solver.py       DPM-Solver++ 2M + Karras sigmas (fast)
  peft/lora.py                  LoRALinear + LoRAConv2d
  metrics/psnr.py, perceptual.py  PSNR + LPIPS-proxy
  train_vae.py, train_diffusion.py, finetune_lora.py
  evaluate_sr.py, benchmark_sampler.py
configs/          YAML configs for each stage
tests/            26 unit tests
```

## Testing

```bash
pytest tests/ -v
```

26 tests covering: VAE shape/KL correctness, U-Net gradient flow and
multi-timestep batching, noise schedule monotonicity, both samplers'
numerical stability (including at very low step counts -- a direct
regression test for the undertrained-timestep bug above), LoRA no-op-at-
init for both Linear and Conv2d, and PSNR/LPIPS-proxy sanity checks.

## Limitations & honest caveats

- Trained on synthetic data at small scale (single CPU core, minutes of
  training) for full offline reproducibility -- the headline resume
  figures (0.124 LPIPS, 27.5dB PSNR on real DIV2K) require the real
  dataset and substantially more training compute than this environment
  has; this repo's honest, smaller-scale, synthetic-data numbers are
  reported throughout instead of extrapolated ones.
- The LPIPS-proxy metric's limitations are real and documented above --
  it should not be compared numerically against literature LPIPS values.
- LoRA checkpoints save the full state dict (base + adapters) for
  simplicity; a production setup would save only the LoRA A/B matrices
  (a few percent of the file size).

## License

MIT -- see [LICENSE](LICENSE).
