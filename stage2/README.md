# HAE Stage 2: Generative Modeling via Riemannian Flow Matching

Training, sampling, Auto-Guidance, and gFID evaluation code for **Stage 2** of the **ICLR 2027** paper **"Hyperspherical Autoencoder for High-Fidelity Image Reconstruction and Generation"** (HAE).

In Stage 2, a Diffusion Transformer (`LightningDiT-XL/1` with QK-Norm, RoPE, RMSNorm, and SwiGLU) is trained directly on the hyperspherical latent space of the frozen Stage 1 HAE encoder:

- **Spherical manifold:** Per-token HAE latents ($C = 1024$) are $L_2$-normalized onto a sphere of radius $R = 32$ during training and sampling, and rescaled to $s = 14$ prior to DC-AE decoding.
- **Riemannian Flow Matching (RFM):** Closed-form spherical linear interpolation (SLERP) geodesics connect data latents $x_0$ and isotropic spherical noise $x_1$, trained with tangent-space velocity MSE plus a radial penalty ($\lambda_{\text{radial}} = 0.1$) under shifted logit-normal timesteps ($\alpha = 8$).
- **Geodesic sampling & Auto-Guidance:** Exponential-map Euler / 2nd-order geodesic Heun integration (`samplers.py`) keeps trajectories strictly on the sphere. For guided sampling on high-dimensional spherical latents, Auto-Guidance with a lightweight weak model (`LightningDiT-S/1` trained for 20 epochs) is supported.

## Layout

| File / Script | Purpose |
| :--- | :--- |
| `train_dit_riemann_qknorm.py` | RFM training script for `LightningDiT` with QK-Norm (`bf16`, local `ImageFolder` or latent cache) |
| `build_latent_cache.py`, `latent_cache_dataset.py` | Multi-GPU precomputation and memory-mapped loader for raw + horizontally flipped fp16 HAE latents |
| `lightningdit.py` | `LightningDiT` architecture (QK-Norm, RoPE, RMSNorm, SwiGLU) |
| `model.py`, `efficientvit_compat.py`, `config_stage2.yaml` | Frozen HAE encoder/decoder wrapper and standalone DC-AE / EfficientViT blocks |
| `samplers.py` | Geodesic exponential-map Euler / Heun sampler (`riemannian_heun_sampler`) with optional Auto-Guidance |
| `data_local.py`, `utils.py` | Local `ImageFolder` dataloader, ADM `center_crop_arr`, and image export helpers |
| `eval_dit_qknorm.py` | Multi-GPU unguided 50k-sample gFID evaluation |
| `eval_dit_ag.py`, `run_ag_final.sh` | Multi-GPU Auto-Guidance gFID evaluation |
| `inference.py`, `inference_ag.py` | Single-GPU class-conditional image sampling (unguided and Auto-Guidance) |
| `launch_*.sh` | Reference 4-GPU `accelerate launch` scripts for 256×256, 512×512, and Auto-Guidance weak models |

## Setup

Run all commands from the `stage2/` directory.

```bash
# 1. Python dependencies (from repository root)
pip install -r ../requirements.txt

# 2. Clone DINOv3 (used by the frozen HAE encoder) and LightningDiT (for models.* helper modules)
git clone https://github.com/facebookresearch/dinov3.git ./dinov3
git clone https://github.com/hustvl/LightningDiT.git ./LightningDiT

# 3. Expose LightningDiT on PYTHONPATH
export PYTHONPATH="$(pwd)/LightningDiT:$(pwd):${PYTHONPATH:-}"
```

### Path Configuration

1. `config_stage2.yaml`: set `dino.repo_path` (`./dinov3`) and `dino.weights_path` (path to `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`).
2. Pass `--vae-ckpt` (your Stage 1 HAE checkpoint, e.g., `hae_no_smoothing.pt`), `--data-root` / `--train-root` (your local ImageNet-1K directory), and `--ref-npz` (`VIRTUAL_imagenet256_labeled.npz` or `VIRTUAL_imagenet512.npz`) via CLI flags (or set the default constants at the top of the scripts / `launch_*.sh`).

## Optional: Precompute HAE Latent Cache

Precomputing HAE latents once eliminates encoder forward passes during Stage 2 training. Each shard stores an fp16 memory-mapped array of shape `(N_shard, 2, 1024, 16, 16)` containing both original and horizontally flipped raw latents (~1.34 TB across ImageNet-1K train):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python build_latent_cache.py \
    --train-root /path/to/imagenet/train \
    --vae-ckpt /path/to/hae_no_smoothing.pt \
    --cache-dir /path/to/latent_cache_train \
    --world 4 \
    --image-size 256 \
    --batch-size 512 \
    --num-workers 16
```

## Training

### 1. LightningDiT-XL/1 (256 × 256, QK-Norm)

```bash
# On-the-fly HAE encoding from local ImageFolder (global batch 1024 = 4 GPUs x 256/GPU)
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --num_processes 4 --num_machines 1 --machine_rank 0 \
    --mixed_precision bf16 --dynamo_backend no \
    train_dit_riemann_qknorm.py \
    --model LightningDiT-XL/1 \
    --data-root /path/to/imagenet \
    --vae-ckpt /path/to/hae_no_smoothing.pt \
    --image-size 256 \
    --lambda-radial 0.1 \
    --batch-size 1024 --num-accumulations 1 \
    --epochs 1000 --num-workers 10 \
    --log-every 50 --ckpt-every 5 --val-every 1000

# Using the precomputed latent cache
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --num_processes 4 --num_machines 1 --machine_rank 0 \
    --mixed_precision bf16 --dynamo_backend no \
    train_dit_riemann_qknorm.py \
    --model LightningDiT-XL/1 \
    --latent-cache /path/to/latent_cache_train \
    --vae-ckpt /path/to/hae_no_smoothing.pt \
    --lambda-radial 0.1 \
    --batch-size 1024 --num-accumulations 1 \
    --epochs 1000 --num-workers 10 \
    --log-every 50 --ckpt-every 5 --val-every 1000
```

Adjust `--num-accumulations` according to GPU memory (per-GPU micro-batch = `batch_size / (num_processes * num_accumulations)`).

### 2. Weak Model for Auto-Guidance (`LightningDiT-S/1`)

Train a smaller `LightningDiT-S/1` model for 20 epochs to pair with `LightningDiT-XL/1` during Auto-Guidance sampling:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --num_processes 4 --num_machines 1 --machine_rank 0 \
    --mixed_precision bf16 --dynamo_backend no \
    train_dit_riemann_qknorm.py \
    --model LightningDiT-S/1 \
    --latent-cache /path/to/latent_cache_train \
    --vae-ckpt /path/to/hae_no_smoothing.pt \
    --lambda-radial 0.1 \
    --batch-size 1024 --num-accumulations 1 \
    --epochs 20 --num-workers 10 \
    --log-every 50 --ckpt-every 5 --val-every 1000
```

### 3. High-Resolution Training (512 × 512) and Resuming

```bash
# 512x512 training from scratch (on-the-fly encoding, 64/GPU x 4 GPUs x 4 accumulation steps = 1024)
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --num_processes 4 --num_machines 1 --machine_rank 0 \
    --mixed_precision bf16 --dynamo_backend no \
    train_dit_riemann_qknorm.py \
    --model LightningDiT-XL/1 \
    --data-root /path/to/imagenet \
    --vae-ckpt /path/to/hae_no_smoothing.pt \
    --image-size 512 \
    --lambda-radial 0.1 \
    --batch-size 1024 --num-accumulations 4 \
    --epochs 80 --num-workers 10 \
    --log-every 50 --ckpt-every 10 --val-every 2000

# Resume from a saved checkpoint directory
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --num_processes 4 --num_machines 1 --machine_rank 0 \
    --mixed_precision bf16 --dynamo_backend no \
    train_dit_riemann_qknorm.py \
    --model LightningDiT-XL/1 \
    --data-root /path/to/imagenet \
    --vae-ckpt /path/to/hae_no_smoothing.pt \
    --image-size 512 \
    --lambda-radial 0.1 \
    --batch-size 1024 --num-accumulations 4 \
    --epochs 200 --num-workers 10 \
    --resume dit_results/000-LightningDiT-XL-1-riemann-qknorm/checkpoints/accelerator_resume \
    --resume-ema dit_results/000-LightningDiT-XL-1-riemann-qknorm/checkpoints/0000080_ema0995.pt \
    --start-epoch 80
```

## Evaluation and Sampling

### gFID Evaluation (50,000 Samples)

```bash
# Unguided gFID for LightningDiT-XL/1 (add --heun for 2nd-order geodesic Heun integration)
python eval_dit_qknorm.py \
    --ckpt dit_results/000-LightningDiT-XL-1-riemann-qknorm/checkpoints/0001000_ema0995.pt \
    --vae-ckpt /path/to/hae_no_smoothing.pt \
    --ref-npz /path/to/VIRTUAL_imagenet256_labeled.npz \
    --model LightningDiT-XL/1 \
    --image-size 256 \
    --num-steps 50 \
    --num-gpus 4

# Auto-Guidance gFID (strong LightningDiT-XL/1 + weak LightningDiT-S/1)
python eval_dit_ag.py \
    --ckpt /path/to/0001000_ema0995.pt \
    --weak-ckpt /path/to/0000020_ema0995.pt \
    --vae-ckpt /path/to/hae_no_smoothing.pt \
    --ref-npz /path/to/VIRTUAL_imagenet256_labeled.npz \
    --model LightningDiT-XL/1 \
    --weak_model LightningDiT-S/1 \
    --ag-scale 1.1 \
    --samples-per-class 50 \
    --image-size 256 \
    --num-gpus 4
```

For quick Auto-Guidance scale selection, pass `--samples-per-class 10` (10k samples), then run the full 50k evaluation (`--samples-per-class 50`) as in `run_ag_final.sh`.

### Class-Conditional Image Generation

```bash
# Unguided sampling
python inference.py \
    --ckpt /path/to/0001000_qknorm_ema.pt \
    --vae_ckpt /path/to/hae_no_smoothing.pt \
    --model LightningDiT-XL/1 \
    --num_steps 50 \
    --bf16 \
    --classes 207 981 985 11 817 292 404 933 \
    --outdir inference_outputs

# Auto-Guidance sampling
python inference_ag.py \
    --ckpt /path/to/0001000_qknorm_ema.pt \
    --weak_ckpt /path/to/0000020_ema0995.pt \
    --vae_ckpt /path/to/hae_no_smoothing.pt \
    --model LightningDiT-XL/1 \
    --weak_model LightningDiT-S/1 \
    --ag_scale 1.4 \
    --num_steps 50 \
    --bf16 \
    --classes 207 981 985 11 817 292 404 933 \
    --outdir inference_outputs
```
