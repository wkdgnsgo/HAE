"""
gFID evaluation for the QK-Norm RFM DiT.

Generates 50,000 samples (50 per class x 1000 classes) across all visible GPUs and
computes FID against the standard ImageNet-256 reference statistics in
VIRTUAL_imagenet256_labeled.npz (precomputed Inception mu/sigma), via pytorch_fid.

Differences vs the original eval_dit.py:
  * use_qknorm=True (matches the trained model)
  * Sample WITHOUT standard CFG. Ordinary classifier-free guidance does not work for
    the 1024-dim spherical latent; only auto-guidance (weak model) applies. The
    original eval_dit.py passed cfg_scale=1.2 to riemannian_heun_sampler, which has
    no such arg and would crash. We call it plainly (no guidance), exactly like
    inference.py / training validation. (To use auto-guidance, pass a weak_model to
    riemannian_heun_sampler.)
  * onnx/onnxsim stubbed so the efficientvit import chain loads.
"""
import os, sys, types, importlib.machinery
os.environ.setdefault("TRITON_CACHE_DIR", "/path/to/workspace/.triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/path/to/workspace/.torchinductor_cache")
for _m in ("onnx", "onnxsim"):
    try: __import__(_m)
    except Exception:
        s = types.ModuleType(_m); s.__spec__ = importlib.machinery.ModuleSpec(_m, loader=None); s.__path__ = []
        if _m == "onnxsim": s.simplify = lambda *a, **k: (None, False)
        sys.modules[_m] = s

import argparse, tempfile
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from tqdm import tqdm

from lightningdit import LightningDiT_models
from model import DinoAutoencoderV3_EarlyFusion
from utils import save_images
from samplers import riemannian_heun_sampler
from pytorch_fid.fid_score import calculate_fid_given_paths

torch.set_float32_matmul_precision("high")

VAE_CKPT = "/path/to/data_root/dinov3_autoencoder/ema_model_step_43000.pt"
REF_NPZ = "/path/to/data_root/dinov3_autoencoder/VIRTUAL_imagenet256_labeled.npz"
VAE_SCALE = 14.0


@torch.no_grad()
def generate(model, vae, labels, image_size, batch_size, device, out_dir, start_idx,
             use_bf16, num_steps, heun):
    os.makedirs(out_dir, exist_ok=True)
    model.eval(); vae.eval()
    ls = image_size // 16
    for i in tqdm(range(0, len(labels), batch_size), desc=f"[{device}] sampling"):
        b = min(batch_size, len(labels) - i)
        z = torch.randn(b, 1024, ls, ls, device=device)
        y = labels[i:i + b].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            samples = riemannian_heun_sampler(
                model=model, latents=z, y=y,
                num_steps=num_steps, heun=heun, timestep_shift=8, radius=32.0,
            ).to(torch.float32)
        samples = F.normalize(samples, dim=1) * VAE_SCALE
        imgs = vae.decode(samples).clamp(0, 1).cpu()
        save_images(imgs, out_dir, start_idx=start_idx + i)


def worker(rank, world_size, args, out_dir):
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    torch.manual_seed(args.seed + rank); torch.cuda.manual_seed_all(args.seed + rank)
    config = OmegaConf.load(args.config)

    model = LightningDiT_models[args.model](
        input_size=args.image_size // 16, num_classes=1000,
        use_qknorm=True, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024).to(device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["ema"] if "ema" in ckpt else ckpt["model"])

    vae = DinoAutoencoderV3_EarlyFusion(decoder_cfg=config.decoder, dino_cfg=config.dino)
    vae.load_state_dict(torch.load(VAE_CKPT, map_location="cpu", weights_only=False), strict=True)
    vae.to(device)

    total = 1000 * 50
    all_labels = torch.arange(1000).repeat_interleave(50)
    per = total // world_size; rem = total % world_size
    local_n = per + (1 if rank < rem else 0)
    start = per * rank + min(rank, rem)
    my_labels = all_labels[start:start + local_n]
    print(f"[Rank {rank}] generating {local_n} samples (start={start})")
    generate(model, vae, my_labels, args.image_size, args.batch_size, device, out_dir, start,
             args.bf16, args.num_steps, args.heun)


def main(args):
    world_size = args.num_gpus or torch.cuda.device_count()
    assert world_size > 0
    out_dir = args.sample_dir or tempfile.mkdtemp(prefix="qknorm_fid_")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Generating 50000 samples into {out_dir} on {world_size} GPUs...")
    mp.spawn(worker, args=(world_size, args, out_dir), nprocs=world_size, join=True)

    n = len([f for f in os.listdir(out_dir) if f.endswith(".png")])
    ref_npz = args.ref_npz or REF_NPZ
    print(f"Generated {n} images. Computing FID vs {ref_npz} ...")
    fid = calculate_fid_given_paths([ref_npz, out_dir], batch_size=256, device="cuda", dims=2048)
    print("=" * 50)
    print(f"  gFID (50k, no guidance, {args.num_steps} steps, heun={args.heun}): {fid:.4f}")
    print(f"  ckpt: {args.ckpt}")
    print("=" * 50)
    return fid


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--config", type=str, default="config_stage2.yaml")
    p.add_argument("--model", type=str, default="LightningDiT-XL/1")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-gpus", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--num-steps", type=int, default=50)
    p.add_argument("--heun", action="store_true", default=False, help="2nd-order geodesic Heun integration")
    p.add_argument("--sample-dir", type=str, default=None)
    p.add_argument("--ref-npz", type=str, default=None, help="FID reference stats npz (default: 256). Use VIRTUAL_imagenet512.npz for 512.")
    main(p.parse_args())
