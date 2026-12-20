"""Distributed gFID evaluation for Riemannian Flow Matching DiT with Auto-Guidance."""

import argparse
import os, sys, types, importlib.machinery
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
os.environ["TRITON_CACHE_DIR"] = "/path/to/workspace/.triton_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/path/to/workspace/.torchinductor_cache"
# Stub optional ONNX export modules transitively imported by efficientvit.
for _m in ("onnx", "onnxsim"):
    try: __import__(_m)
    except Exception:
        s = types.ModuleType(_m); s.__spec__ = importlib.machinery.ModuleSpec(_m, loader=None); s.__path__ = []
        if _m == "onnxsim": s.simplify = lambda *a, **k: (None, False)
        sys.modules[_m] = s
import torch
import tempfile
from omegaconf import OmegaConf
from tqdm import tqdm
import torch.multiprocessing as mp

from lightningdit import LightningDiT_models
from model import DinoAutoencoderV3_EarlyFusion
from utils import save_images
from DDT import DDT_models, DiTwDDTHead

from samplers import riemannian_heun_sampler

from pytorch_fid.fid_score import calculate_fid_given_paths
import torch.nn.functional as F
torch.set_float32_matmul_precision('high')

@torch.no_grad()
def generate_samples(model, weak_model, vae, labels_to_generate, image_size, batch_size, device, out_dir, args, global_start_idx=0):
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    if weak_model is not None:
        weak_model.eval()
    vae.eval()

    num_steps = 50
    num_samples = len(labels_to_generate)
    
    VAE_SCALE = 14
    time_dist_shift = 8

    for i in tqdm(range(0, num_samples, batch_size), desc=f"Sampling @ {out_dir}"):
        b = min(batch_size, num_samples - i)
        
        z = torch.randn(b, 1024, image_size // 16, image_size // 16, device=device)
        y = labels_to_generate[i : i + b].to(device)

        samples = riemannian_heun_sampler(
            model=model,
            latents=z,
            y=y,
            weak_model=weak_model,   
            ag_scale=args.ag_scale, 
            num_steps=num_steps,
            heun=False,
            timestep_shift=time_dist_shift,
        ).to(torch.float32)

        samples = F.normalize(samples, dim=1) * VAE_SCALE
        imgs = (vae.decode(samples)).clamp(0, 1).cpu()
        save_images(imgs, out_dir, start_idx=global_start_idx+i)


def worker(rank, world_size, args, out_dir):
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"

    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    config = OmegaConf.load(args.config)
    
    # 1. Main (Strong) Model Load
    print(f"[Rank {rank}] Loading Strong Model: {args.model}")
    model = LightningDiT_models[args.model](
        input_size=args.image_size // 16,
        num_classes=1000,
        use_qknorm=True, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024
    ).to(device)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["ema"] if "ema" in ckpt else ckpt["model"])

    # 2. Weak Model Load (Optional)
    weak_model = None
    if args.ag_scale != 0.0 and args.weak_ckpt is not None:
        print(f"[Rank {rank}] Loading Weak Model: {args.weak_model} for Auto-Guidance (Scale: {args.ag_scale})")
        weak_model = LightningDiT_models[args.weak_model](
            input_size=args.image_size // 16,
            num_classes=1000,
            use_qknorm=True, use_swiglu=True, use_rope=True, use_rmsnorm=True,
            wo_shift=False, in_channels=1024
        ).to(device)
        
        w_ckpt = torch.load(args.weak_ckpt, map_location="cpu", weights_only=False)
        weak_model.load_state_dict(w_ckpt["ema"] if "ema" in w_ckpt else w_ckpt["model"], strict=True)
        weak_model.eval()

    # 3. VAE Load
    vae = DinoAutoencoderV3_EarlyFusion(
        decoder_cfg=config.decoder,
        dino_cfg=config.dino,
    )
    vae_state = torch.load("ema_model_step_43000.pt", map_location="cpu", weights_only=False)
    vae.load_state_dict(vae_state, strict=True)
    vae.to(device)

    # Stratified Sampling Logic
    num_classes = 1000
    samples_per_class = args.samples_per_class
    total_samples = num_classes * samples_per_class
    
    all_labels_global = torch.arange(num_classes).repeat_interleave(samples_per_class)
    
    samples_per_gpu = total_samples // world_size
    rem = total_samples % world_size
    
    global_start_idx = samples_per_gpu * rank + min(rank, rem)
    local_num_samples = samples_per_gpu + (1 if rank < rem else 0)
    
    my_labels = all_labels_global[global_start_idx : global_start_idx + local_num_samples]

    generate_samples(
        model=model,
        weak_model=weak_model, 
        vae=vae,
        labels_to_generate=my_labels,
        image_size=args.image_size,
        batch_size=args.batch_size,
        device=device,
        out_dir=out_dir,
        args=args,
        global_start_idx=global_start_idx
    )


def main(args):
    if args.num_gpus is None:
        world_size = torch.cuda.device_count()
    else:
        world_size = args.num_gpus

    assert world_size > 0, "No CUDA GPUs found."
    
    target_total = 1000 * 50
    if args.num_samples != target_total:
        print(f"Warning: Generating {target_total} samples for standardized FID calculation.")
    
    with tempfile.TemporaryDirectory() as tmpdirname:
        mp.spawn(
            worker,
            args=(world_size, args, tmpdirname),
            nprocs=world_size,
            join=True
        )

        print("Calculating FID...")
        ref_npz = args.ref_npz or "VIRTUAL_imagenet256_labeled.npz"
        fid = calculate_fid_given_paths(
            [ref_npz, tmpdirname],
            batch_size=64,
            device="cuda",
            dims=2048,
        )
        print("FID:", fid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Strong Model Args
    parser.add_argument("--ckpt", type=str, required=True, help="Path to Strong Model checkpoint")
    parser.add_argument("--model", type=str, default="LightningDiT-XL/1", help="Strong Model architecture")
    
    # Weak Model Args
    parser.add_argument("--weak-ckpt", type=str, default="/path/to/data_root/dinov3_autoencoder/dit_results/035-LightningDiT-S-1-riemann/checkpoints/0000020_ema0995.pt", help="Path to Weak Model checkpoint")
    parser.add_argument("--weak_model", type=str, default="LightningDiT-S/1", help="Weak Model architecture (e.g., LightningDiT-S/1)")
    parser.add_argument("--ag-scale", type=float, default=1.3)

    # Common Args
    parser.add_argument("--config", type=str, default="config_stage2.yaml")
    parser.add_argument("--results-dir", type=str, default="fid_eval")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-samples", type=int, default=50000)
    parser.add_argument("--samples-per-class", type=int, default=50, help="images per class; 50 -> 50k total (standard gFID). Use smaller for a cheap scale sweep.")
    parser.add_argument("--ref-npz", type=str, default=None, help="FID reference stats npz (default 256; use VIRTUAL_imagenet512.npz for 512)")
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    main(args)