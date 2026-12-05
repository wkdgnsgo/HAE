import argparse
import os
import tempfile
import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from omegaconf import OmegaConf
from tqdm import tqdm

os.environ["TRITON_CACHE_DIR"] = "/path/to/workspace/.triton_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/path/to/workspace/.torchinductor_cache"

from lightningdit import LightningDiT_models
from model import DinoAutoencoderV3_EarlyFusion
from samplers import riemannian_heun_sampler

torch.set_float32_matmul_precision('high')

@torch.no_grad()
def generate_samples_to_numpy(model, weak_model, vae, labels_to_generate, image_size, batch_size, ag_scale, device, rank, tmpdirname):
    """
    Collects images per GPU into a temporary npy file instead of writing image files.
    (with auto-guidance)
    """
    model.eval()
    if weak_model is not None:
        weak_model.eval()
    vae.eval()

    num_steps = 50
    num_samples = len(labels_to_generate)
    VAE_SCALE = 14
    time_dist_shift = 8

    all_images = []

    for i in tqdm(range(0, num_samples, batch_size), desc=f"Rank {rank} Sampling"):
        b = min(batch_size, num_samples - i)
        
        z = torch.randn(b, 1024, image_size // 16, image_size // 16, device=device)
        y = labels_to_generate[i : i + b].to(device)

        samples = riemannian_heun_sampler(
            model=model,
            latents=z,
            y=y,
            weak_model=weak_model,
            ag_scale=ag_scale,
            num_steps=num_steps,
            heun=False,
            guidance_low=0.0,
            guidance_high=1.0,
            timestep_shift=time_dist_shift,
        ).to(torch.float32)

        samples = F.normalize(samples, dim=1) * VAE_SCALE
        
        imgs = vae.decode(samples).clamp(0, 1).cpu()
        imgs = (imgs.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
        
        all_images.append(imgs)

    all_images = np.concatenate(all_images, axis=0)
    
    tmp_path = os.path.join(tmpdirname, f"samples_rank_{rank}.npy")
    np.save(tmp_path, all_images)


def worker(rank, world_size, args, tmpdirname):
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"

    # Reproducibility
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    config = OmegaConf.load(args.config)

    # 1. Load Strong Model
    model = LightningDiT_models[args.model](
        input_size=16,
        num_classes=1000,
        use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024
    ).to(device)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["ema"] if "ema" in ckpt else ckpt["model"], strict=True)
    
    # 2. Load Weak Model for Auto-Guidance
    if args.weak_ckpt:
        weak_model = LightningDiT_models[args.weak_model](
            input_size=16,
            num_classes=1000,
            use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
            wo_shift=False, in_channels=1024
        ).to(device)

        weak_ckpt = torch.load(args.weak_ckpt, map_location="cpu", weights_only=False)
        weak_model.load_state_dict(weak_ckpt["ema"] if "ema" in weak_ckpt else weak_ckpt["model"], strict=True)
    else:
        weak_model = None

    # 3. Load VAE
    vae = DinoAutoencoderV3_EarlyFusion(
        decoder_cfg=config.decoder,
        dino_cfg=config.dino,
    )
    vae_state = torch.load("/path/to/data_root/dinov3_autoencoder/output_gan_tau55/ema_model_step_43000.pt", map_location="cpu", weights_only=False)
    vae.load_state_dict(vae_state, strict=True)
    vae.to(device)

    num_classes = 1000
    samples_per_class = args.num_samples // num_classes
    total_samples = num_classes * samples_per_class
    
    all_labels_global = torch.arange(num_classes).repeat_interleave(samples_per_class)
    
    samples_per_gpu = total_samples // world_size
    rem = total_samples % world_size
    
    local_num_samples = samples_per_gpu + (1 if rank < rem else 0)
    global_start_idx = samples_per_gpu * rank + min(rank, rem)
    
    my_labels = all_labels_global[global_start_idx : global_start_idx + local_num_samples]

    print(f"[Rank {rank}] Generating {local_num_samples} samples...")

    generate_samples_to_numpy(
        model=model,
        weak_model=weak_model,
        vae=vae,
        labels_to_generate=my_labels,
        image_size=args.image_size,
        batch_size=args.batch_size,
        ag_scale=args.ag_scale,
        device=device,
        rank=rank,
        tmpdirname=tmpdirname
    )


def main(args):
    world_size = args.num_gpus if args.num_gpus is not None else torch.cuda.device_count()
    assert world_size > 0, "No CUDA GPUs found."
    
    target_total = 1000 * 50
    if args.num_samples != target_total:
        print(f"Warning: --num-samples {args.num_samples} is typically {target_total} for standardized FID.")
    
    os.makedirs(args.results_dir, exist_ok=True)
    
    ag_str = f"_ag{args.ag_scale}" if args.weak_ckpt else ""
    out_npz_path = os.path.join(args.results_dir, f"sample_batch{ag_str}.npz")

    with tempfile.TemporaryDirectory() as tmpdirname:
        mp.spawn(
            worker,
            args=(world_size, args, tmpdirname),
            nprocs=world_size,
            join=True
        )

        print("Gathering generated samples from all GPUs...")
        all_samples = []
        for rank in range(world_size):
            part_path = os.path.join(tmpdirname, f"samples_rank_{rank}.npy")
            all_samples.append(np.load(part_path))
            
        final_array = np.concatenate(all_samples, axis=0)
        
        print(f"Saving merged array of shape {final_array.shape} to {out_npz_path}...")
        
        np.savez(out_npz_path, arr_0=final_array)
        
        print(f"Saved successfully! You can now pass '{out_npz_path}' to the TensorFlow Evaluator.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # Auto-Guidance Settings
    parser.add_argument("--weak-ckpt", type=str, default="/path/to/data_root/dinov3_autoencoder/dit_results/035-LightningDiT-S-1-riemann/checkpoints/0000020_ema0995.pt", help="Path to weak model checkpoint")
    parser.add_argument("--weak-model", type=str, default="LightningDiT-S/1")
    parser.add_argument("--ag-scale", type=float, default=1.4)
    
    # Standard Settings
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--config", type=str, default="config_stage2.yaml")
    parser.add_argument("--results-dir", type=str, default="fid_eval")
    parser.add_argument("--model", type=str, default="LightningDiT-XL/1")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-samples", type=int, default=50000)
    parser.add_argument("--num-gpus", type=int, default=8, help="default: use all visible GPUs")
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    main(args)