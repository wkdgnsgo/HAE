import argparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
os.environ["TRITON_CACHE_DIR"] = "/path/to/workspace/.triton_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/path/to/workspace/.torchinductor_cache"
import torch
import tempfile
from omegaconf import OmegaConf
from tqdm import tqdm
import torch.multiprocessing as mp

from model import DinoAutoencoderV3_EarlyFusion
from utils import save_images
from samplers import riemannian_euler_sampler, projected_euler_sampler, riemannian_heun_sampler
from DDT import DDT_models, DiTwDDTHead
from lightningdit import LightningDiT_models

from pytorch_fid.fid_score import calculate_fid_given_paths
import torch.nn.functional as F


@torch.no_grad()
def generate_samples(model, vae, labels_to_generate, image_size, batch_size, device, out_dir, vae_scale, global_start_idx=0):
    """
    Args:
        labels_to_generate (Tensor): class labels this GPU generates (1D tensor)
        vae_scale (float): VAE scale to apply
    """
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    vae.eval()

    num_steps = 50
    num_samples = len(labels_to_generate)

    time_dist_shift = 8

    for i in tqdm(range(0, num_samples, batch_size), desc=f"Scale {vae_scale} Sampling", position=int(device.split(':')[-1])):
        b = min(batch_size, num_samples - i)
        
        z = torch.randn(b, 1024, image_size // 16, image_size // 16, device=device)
        y = labels_to_generate[i : i + b].to(device)

        samples = riemannian_heun_sampler(
            model=model,
            latents=z,
            timestep_shift=time_dist_shift,
            y=y,
        ).to(torch.float32)
        
        samples = F.normalize(samples, dim=1) * vae_scale
        
        imgs = (vae.decode(samples)).clamp(0, 1).cpu()
        save_images(imgs, out_dir, start_idx=global_start_idx+i)


def worker(rank, world_size, args, return_dict):
    """
    Each GPU generates all 50,000 images with its own VAE scale and then measures FID.
    """
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"

    scales = [13.0, 14, 15, 16.0]
    if rank >= len(scales):
        return
    
    current_vae_scale = scales[rank]

    # Reproducibility
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    config = OmegaConf.load(args.config)

    # Load model

    model = LightningDiT_models[args.model](
        input_size=16,
        num_classes=1000,
        use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024
    ).to(device)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["ema"] if "ema" in ckpt else ckpt["model"])

    # Load VAE
    vae = DinoAutoencoderV3_EarlyFusion(
        decoder_cfg=config.decoder,
        dino_cfg=config.dino,
    )
    vae_state = torch.load("/path/to/data_root/dinov3_autoencoder/ema_model_step_43000.pt", map_location="cpu", weights_only=False)
    vae.load_state_dict(vae_state, strict=True)
    vae.to(device)

    num_classes = 1000
    samples_per_class = 50
    total_samples = num_classes * samples_per_class
    
    all_labels_global = torch.arange(num_classes).repeat_interleave(samples_per_class)

    print(f"[Rank {rank}] start: VAE_SCALE = {current_vae_scale}, images to generate = {total_samples}")

    with tempfile.TemporaryDirectory() as tmpdirname:
        generate_samples(
            model=model,
            vae=vae,
            labels_to_generate=all_labels_global,
            image_size=args.image_size,
            batch_size=args.batch_size,
            device=device,
            out_dir=tmpdirname,
            vae_scale=current_vae_scale,
            global_start_idx=0
        )

        print(f"[Rank {rank}] generation done. VAE_SCALE = {current_vae_scale}, computing FID...")
        
        fid = calculate_fid_given_paths(
            ["VIRTUAL_imagenet256_labeled.npz", tmpdirname],
            batch_size=256,
            device=device,
            dims=2048,
        )
        
        print(f"[Rank {rank}] done. VAE_SCALE = {current_vae_scale} | FID = {fid:.4f}")
        return_dict[current_vae_scale] = fid


def main(args):
    world_size = 4 
    if torch.cuda.device_count() < 4:
        raise ValueError(f"This script needs 4 GPUs but found {torch.cuda.device_count()}.")

    target_total = 1000 * 50
    if args.num_samples != target_total:
        print(f"Warning: --num-samples {args.num_samples} is ignored.")
        print(f"Each GPU generates a fixed {target_total} images (50 per class) for standard FID.")

    manager = mp.Manager()
    return_dict = manager.dict()

    mp.spawn(
        worker,
        args=(world_size, args, return_dict),
        nprocs=world_size,
        join=True
    )

    print("\n" + "="*40)
    print("         FID summary")
    print("="*40)
    for scale in sorted(return_dict.keys()):
        print(f"  VAE_SCALE: {scale:<4.1f}  ->  FID: {return_dict[scale]:.4f}")
    print("="*40)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--config", type=str, default="config_stage2.yaml")
    parser.add_argument("--results-dir", type=str, default="fid_eval")
    parser.add_argument("--model", type=str, default="LightningDiT-XL/1")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-samples", type=int, default=50000)

    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    main(args)