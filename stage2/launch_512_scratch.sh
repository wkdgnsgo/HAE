#!/bin/bash
# HAE 512x512 RFM DiT (LightningDiT-XL/1) from scratch, on-the-fly encoding.
# 4x B200, GLOBAL batch 1024 = 64/GPU x accum 4 (max micro that fits; 128/GPU OOMs).
# ~379 img/s -> ~56 min/epoch. Initial target 80 epochs (~3.1 days); extend if still improving.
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
  --mixed_precision bf16 --dynamo_backend no --main_process_port 29630 \
  train_dit_riemann_qknorm.py \
    --model LightningDiT-XL/1 \
    --image-size 512 \
    --lambda-radial 0.1 \
    --batch-size 1024 --num-accumulations 4 \
    --epochs 80 --num-workers 10 \
    --log-every 50 --ckpt-every 10 --val-every 2000
