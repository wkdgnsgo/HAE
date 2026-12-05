#!/bin/bash
# Resume 512 XL/1 training from ep80 to ep200.
set -e
cd /path/to/data_root/dinov3_autoencoder
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TRITON_CACHE_DIR=/path/to/workspace/.triton_cache
export TORCHINDUCTOR_CACHE_DIR=/path/to/workspace/.torchinductor_cache
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ACC=accelerate
CKDIR=dit_results/017-LightningDiT-XL-1-riemann-qknorm/checkpoints

$ACC launch \
  --num_processes 4 --num_machines 1 --machine_rank 0 \
  --mixed_precision bf16 --dynamo_backend no --main_process_port 29632 \
  train_dit_riemann_qknorm.py \
    --model LightningDiT-XL/1 \
    --image-size 512 \
    --lambda-radial 0.1 \
    --batch-size 1024 --num-accumulations 4 \
    --epochs 200 --num-workers 10 \
    --log-every 50 --ckpt-every 10 --val-every 2000 \
    --resume "$CKDIR/accelerator_resume" \
    --resume-ema "$CKDIR/0000080_ema0995.pt" \
    --start-epoch 80
