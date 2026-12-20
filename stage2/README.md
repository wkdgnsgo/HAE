# HAE Stage 2: Generative Modeling via Riemannian Flow Matching

Training, sampling, Auto-Guidance, and gFID evaluation code for **Stage 2** of the **ICLR 2027** paper **"Hyperspherical Autoencoder for High-Fidelity Image Reconstruction and Generation"** (HAE).

In Stage 2, a Diffusion Transformer (`LightningDiT-XL/1` or `DDT-XL/1` with QK-Norm, RoPE, RMSNorm, and SwiGLU) is trained directly on the hyperspherical latent space of the frozen Stage 1 HAE encoder:

- **Spherical manifold:** Per-token HAE latents ($C = 1024$) are $L_2$-normalized onto a sphere of radius $R = 32$ during training and sampling, and rescaled to $s = 14$ prior to DC-AE decoding.
- **Riemannian Flow Matching (RFM):** Closed-form spherical linear interpolation (SLERP) geodesics connect data latents $x_0$ and isotropic spherical noise $x_1$, trained with tangent-space velocity MSE plus a radial penalty ($\lambda_{\text{radial}} = 0.1$) under shifted logit-normal timesteps ($\alpha = 8$).
- **Geodesic sampling & Auto-Guidance:** Exponential-map Euler / 2nd-order geodesic Heun integration (`samplers.py`) keeps trajectories strictly on the sphere. For guided sampling on high-dimensional spherical latents, Auto-Guidance with a lightweight weak model (`LightningDiT-S/1` trained for 20 epochs) is supported.

## Layout

| File / Script | Purpose |
| :--- | :--- |
| `train_dit_riemann_qknorm.py` | Primary RFM training script for `LightningDiT` with QK-Norm (`bf16`, local `ImageFolder` or latent cache) |
| `train_ddt_riemann_qknorm.py` | Primary RFM training script for `DDT` (`DiTwDDTHead`) with QK-Norm |
| `build_latent_cache.py`, `latent_cache_dataset.py` | Multi-GPU precomputation and memory-mapped loader for raw + horizontally flipped fp16 HAE latents |
| `lightningdit.py`, `DDT.py`, `model_utils.py` | `LightningDiT` and `DDT` architectures and attention/normalization primitives |
| `samplers.py` | Geodesic exponential-map Euler / Heun sampler (`riemannian_heun_sampler`) with optional Auto-Guidance |
| `eval_dit_qknorm.py`, `eval_ddt_qknorm.py` | Multi-GPU unguided 50k-sample gFID evaluation |
| `eval_dit_ag.py`, `run_ag_*.sh` | Multi-GPU Auto-Guidance gFID evaluation and weak-checkpoint / guidance-scale sweep scripts |
| `inference.py`, `inference_ag.py`, `inference_class.py`, `mosaic_inf.py` | Single-GPU class-conditional sampling, Auto-Guidance visualization, latent-scale comparison, and mosaic generation |
| `launch_*.sh`, `cache_then_train_ddt.sh` | Reference 4-GPU `accelerate launch` scripts for 256×256, 512×512, weak models, and checkpoint resumption |
| `analysis*.py`, `investigation.py`, `magnitude_test.py`, `recon*.py` | Latent norm, angular-error, geodesic-trajectory, and reconstruction rFID/PSNR diagnostics |
| `train_dit_riemann.py`, `train_ddt_riemann*.py`, `train_dit_fm.py` | Earlier RFM and Euclidean Flow Matching baselines with W&B logging |

## Setup

Run all commands from the `stage2/` directory.

```bash
# 1. Python dependencies (from repository root)
pip install -r ../requirements.txt

# 2. Clone DINOv3 (used by the frozen HAE encoder) and LightningDiT (for models.* helper modules)
git clone https://github.com/facebookresearch/dinov3.git ./dinov3
git clone https://github.com/hustvl/LightningDiT.git ./LightningDiT

# 3. Expose bundled EfficientViT (../src) and LightningDiT on PYTHONPATH
export PYTHONPATH="$(pwd)/../src:$(pwd)/LightningDiT:$(pwd):${PYTHONPATH:-}"
```

### Path Configuration

Machine-specific dataset and checkpoint paths are written as `/path/to/...` placeholders. Before running training or evaluation, update:

1. `config_stage2.yaml`: set `dino.repo_path` (`./dinov3`) and `dino.weights_path` (path to `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`).
2. `data_local.py`: set `DEFAULT_ROOT` to your local ImageNet-1K root (`<root>/train/<synset>/*.JPEG`).
3. `train_dit_riemann_qknorm.py`, `train_ddt_riemann_qknorm.py`, `build_latent_cache.py`, `eval_dit_qknorm.py`, `eval_ddt_qknorm.py`: set `VAE_CKPT` to your Stage 1 HAE checkpoint (e.g., `hae_no_smoothing.pt` or your trained Stage 1 EMA checkpoint), `TRAIN_ROOT` to `<imagenet>/train`, and `REF_NPZ` to the ADM ImageNet reference statistics (`VIRTUAL_imagenet256_labeled.npz` or `VIRTUAL_imagenet512.npz`).

## Optional: Precompute HAE Latent Cache

Precomputing HAE latents once eliminates encoder forward passes during Stage 2 training. Each shard stores an fp16 memory-mapped array of shape `(N_shard, 2, 1024, 16, 16)` containing both original and horizontally flipped raw latents (~1.34 TB across ImageNet-1K train):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python build_latent_cache.py \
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
    --lambda-radial 0.1 \
    --batch-size 1024 --num-accumulations 1 \
    --epochs 1000 --num-workers 10 \
    --log-every 50 --ckpt-every 5 --val-every 1000
```

Adjust `--num-accumulations` according to GPU memory (per-GPU micro-batch = `batch_size / (num_processes * num_accumulations)`).

### 2. DDT-XL/1 (256 × 256, QK-Norm)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --num_processes 4 --num_machines 1 --machine_rank 0 \
    --mixed_precision bf16 --dynamo_backend no \
    train_ddt_riemann_qknorm.py \
    --model DDT-XL/1 \
    --latent-cache /path/to/latent_cache_train \
    --batch-size 1024 --num-accumulations 2 \
    --epochs 80 --num-workers 10 \
    --log-every 50 --ckpt-every 5 --val-every 1000
```

### 3. Weak Model for Auto-Guidance (`LightningDiT-S/1`)

Train a smaller `LightningDiT-S/1` model for 20 epochs to pair with `LightningDiT-XL/1` during Auto-Guidance sampling:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --num_processes 4 --num_machines 1 --machine_rank 0 \
    --mixed_precision bf16 --dynamo_backend no \
    train_dit_riemann_qknorm.py \
    --model LightningDiT-S/1 \
    --latent-cache /path/to/latent_cache_train \
    --lambda-radial 0.1 \
    --batch-size 1024 --num-accumulations 1 \
    --epochs 20 --num-workers 10 \
    --log-every 50 --ckpt-every 5 --val-every 1000
```

### 4. High-Resolution Training (512 × 512) and Resuming

```bash
# 512x512 training from scratch (on-the-fly encoding, 64/GPU x 4 GPUs x 4 accumulation steps = 1024)
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --num_processes 4 --num_machines 1 --machine_rank 0 \
    --mixed_precision bf16 --dynamo_backend no \
    train_dit_riemann_qknorm.py \
    --model LightningDiT-XL/1 \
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
    --model LightningDiT-XL/1 \
    --image-size 256 \
    --num-steps 50 \
    --num-gpus 4 \
    --ref-npz /path/to/VIRTUAL_imagenet256_labeled.npz

# Unguided gFID for DDT-XL/1
python eval_ddt_qknorm.py \
    --ckpt dit_results/000-DDT-XL-1-riemann-qknorm/checkpoints/0000080_ema0995.pt \
    --model DDT-XL/1 \
    --image-size 256 \
    --num-steps 50 \
    --num-gpus 4

# Auto-Guidance gFID (strong LightningDiT-XL/1 + weak LightningDiT-S/1)
python eval_dit_ag.py \
    --ckpt /path/to/0001000_ema0995.pt \
    --weak-ckpt /path/to/0000020_ema0995.pt \
    --model LightningDiT-XL/1 \
    --weak_model LightningDiT-S/1 \
    --ag-scale 1.1 \
    --samples-per-class 50 \
    --image-size 256 \
    --num-gpus 4 \
    --ref-npz /path/to/VIRTUAL_imagenet256_labeled.npz
```

For quick Auto-Guidance hyperparameter selection, pass `--samples-per-class 10` (10k samples) as shown in `run_ag_sweep.sh` and `run_ag_weak_sweep.sh`, then run full 50k evaluation (`--samples-per-class 50`) as in `run_ag_final.sh`.

### Class-Conditional Image Generation

```bash
# Auto-Guidance sampling for selected ImageNet classes
python inference_ag.py \
    --ckpt /path/to/strong_ckpt.pt \
    --weak_ckpt /path/to/weak_ckpt.pt \
    --vae_ckpt /path/to/hae_ckpt.pt \
    --model LightningDiT-XL/1 \
    --weak_model LightningDiT-S/1 \
    --ag_scale 1.4 \
    --num_steps 50 \
    --bf16 \
    --classes 207 981 985 11 817 292 404 933 \
    --outdir inference_outputs
```
