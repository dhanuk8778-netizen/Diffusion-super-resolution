#!/usr/bin/env bash
# Runs the entire pipeline end-to-end:
#   1. Train the VAE latent compressor
#   2. Pretrain the base diffusion model on domain A
#   3. Train the perceptual-proxy metric backbone
#   4. LoRA fine-tune on domain B ("DIV2K-proxy")
#   5. Evaluate PSNR + LPIPS-proxy across bicubic/base/LoRA
#   6. Benchmark DPM++ 2M Karras step-pruning speed/quality
#
# Usage: bash scripts/run_full_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.

echo "=== [1/6] Training VAE ==="
python -m src.train_vae

echo "=== [2/6] Pretraining base diffusion model (domain A) ==="
python -m src.train_diffusion --domain a --out checkpoints/unet_base.pt

echo "=== [3/6] Training perceptual-proxy metric backbone ==="
python -m src.metrics.train_perceptual_net

echo "=== [4/6] LoRA fine-tuning (domain B) ==="
python -m src.finetune_lora

echo "=== [5/6] Evaluating SR quality (bicubic / base / LoRA) ==="
python -m src.evaluate_sr

echo "=== [6/6] Benchmarking DPM++ 2M Karras step-pruning ==="
python -m src.benchmark_sampler

echo "Done. See results/*.json for all metrics."
