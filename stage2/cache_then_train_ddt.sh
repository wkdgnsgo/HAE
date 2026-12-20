#!/bin/bash
# 1) Build the full HAE latent cache (4 GPUs, fused orig+flip, fp16).
# 2) Auto-start DDT-XL qknorm training on the cached latents (global batch 1024, 20 epochs).
set -e
cd /path/to/data_root/dinov3_autoencoder
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TRITON_CACHE_DIR=/path/to/workspace/.triton_cache
export TORCHINDUCTOR_CACHE_DIR=/path/to/workspace/.torchinductor_cache
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=python
ACC=accelerate
CACHE=/path/to/data_root/dinov3_autoencoder/latent_cache_train

echo "================ [1/2] BUILD LATENT CACHE $(date) ================"
$PY build_latent_cache.py --cache-dir "$CACHE" --world 4 --batch-size 512 --num-workers 16

echo "================ [2/2] START DDT-XL qknorm TRAINING (cached) $(date) ================"
$ACC launch \
  --num_processes 4 --num_machines 1 --machine_rank 0 \
  --mixed_precision bf16 --dynamo_backend no --main_process_port 29579 \
  train_ddt_riemann_qknorm.py \
    --model DDT-XL/1 \
    --latent-cache "$CACHE" \
    --batch-size 1024 --num-accumulations 2 \
    --epochs 20 --num-workers 10 \
    --log-every 50 --ckpt-every 5 --val-every 1000
echo "================ DONE $(date) ================"
