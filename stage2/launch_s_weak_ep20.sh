#!/bin/bash
# Train 256x256 LightningDiT-S/1 (QK-Norm, RFM) weak model for Auto-Guidance:
# 4 GPUs, global batch 1024, bf16, 20 epochs.
set -e
cd /path/to/data_root/dinov3_autoencoder
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TRITON_CACHE_DIR=/path/to/workspace/.triton_cache
export TORCHINDUCTOR_CACHE_DIR=/path/to/workspace/.torchinductor_cache
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ACC=accelerate

$ACC launch \
  --num_processes 4 --num_machines 1 --machine_rank 0 \
  --mixed_precision bf16 --dynamo_backend no --main_process_port 29610 \
  train_dit_riemann_qknorm.py \
    --model LightningDiT-S/1 \
    --latent-cache /path/to/data_root/dinov3_autoencoder/latent_cache_train \
    --lambda-radial 0.1 \
    --batch-size 1024 --num-accumulations 1 \
    --epochs 20 --num-workers 10 \
    --log-every 50 --ckpt-every 5 --val-every 1000
