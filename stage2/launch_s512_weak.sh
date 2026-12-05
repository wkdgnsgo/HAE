#!/bin/bash
# LightningDiT-S/1 weak model at 512 for auto-guidance (pairs with the 512 XL ep100 strong).
# From scratch, 20 epochs, on-the-fly encoding, global batch 1024 = 128/GPU x accum 2
# (S itself is tiny; DINOv3 encode dominates memory/compute).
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
  --mixed_precision bf16 --dynamo_backend no --main_process_port 29640 \
  train_dit_riemann_qknorm.py \
    --model LightningDiT-S/1 \
    --image-size 512 \
    --lambda-radial 0.1 \
    --batch-size 1024 --num-accumulations 2 \
    --epochs 20 --num-workers 10 \
    --log-every 50 --ckpt-every 5 --val-every 100000
