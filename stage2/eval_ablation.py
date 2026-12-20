import argparse
import os
os.environ["TRITON_CACHE_DIR"] = "/path/to/workspace/.triton_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/path/to/workspace/.torchinductor_cache"
import torch
import tempfile
from omegaconf import OmegaConf
from tqdm import tqdm
import torch.multiprocessing as mp

from lightningdit import LightningDiT_models
from model import DinoAutoencoderV3_EarlyFusion
from utils import save_images
from samplers import riemannian_heun_sampler
from DDT import DDT_models
from pytorch_fid.fid_score import calculate_fid_given_paths
import torch.nn.functional as F

torch.set_float32_matmul_precision('high')


@torch.no_grad()
def generate_samples(model, vae, labels_to_generate, image_size, batch_size, device, out_dir, global_start_idx=0, vae_scale=14.0):
    """
    Args:
        labels_to_generate (Tensor): class labels this GPU generates (1D tensor)
        vae_scale (float): scale multiplied onto the normalized sample before decoding
    """
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    vae.eval()

    num_steps = 50
    num_samples = len(labels_to_generate)
    
    time_dist_shift = 8

    for i in tqdm(range(0, num_samples, batch_size), desc=f"Sampling @ VAE_SCALE {vae_scale}"):
        b = min(batch_size, num_samples - i)
        
        z = torch.randn(b, 1024, image_size // 16, image_size // 16, device=device)
        t = torch.ones(b, device=device)
        
        y = labels_to_generate[i : i + b].to(device)

        model_kwargs = dict(y=y)

        samples = riemannian_heun_sampler(
            model=model,
            latents=z,
            y=y,
            num_steps=num_steps,
            heun=False,
            cfg_scale=1.0,
            guidance_low=0.0,
            guidance_high=1.0,
            timestep_shift=time_dist_shift,
        ).to(torch.float32)
        
        samples = F.normalize(samples, dim=1) * vae_scale
        
        imgs = (vae.decode(samples)).clamp(0, 1).cpu()
        save_images(imgs, out_dir, start_idx=global_start_idx+i)


def worker(rank, world_size, args, out_dir, current_vae_scale):
    """
    One process per GPU.
    """
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"

    # Reproducibility: different seed per rank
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
    total_samples = num_classes * samples_per_class # 50000
    
    all_labels_global = torch.arange(num_classes).repeat_interleave(samples_per_class)
    
    samples_per_gpu = total_samples // world_size
    rem = total_samples % world_size
    
    local_num_samples = samples_per_gpu + (1 if rank < rem else 0)
    global_start_idx = samples_per_gpu * rank + min(rank, rem)
    
    my_labels = all_labels_global[global_start_idx : global_start_idx + local_num_samples]

    if rank == 0:
        print(f"\n[Rank 0] Start generation for VAE_SCALE: {current_vae_scale}")

    generate_samples(
        model=model,
        vae=vae,
        labels_to_generate=my_labels,
        image_size=args.image_size,
        batch_size=args.batch_size,
        device=device,
        out_dir=out_dir,
        global_start_idx=global_start_idx,
        vae_scale=current_vae_scale
    )


def main(args):

    # Determine GPU count
    if args.num_gpus is None:
        world_size = torch.cuda.device_count()
    else:
        world_size = args.num_gpus

    assert world_size > 0, "No CUDA GPUs found."
    
    target_total = 1000 * 50
    if args.num_samples != target_total:
        print(f"Warning: --num-samples {args.num_samples} is ignored.")
        print(f"Generating {target_total} samples (50 per class) for standardized FID calculation.")
    
    fid_results = {}

    for current_vae_scale in range(8, 21):
        scale_val = float(current_vae_scale)
        print(f"\n{'='*50}")
        print(f"  Running pipeline for VAE_SCALE: {scale_val}")
        print(f"{'='*50}")

        with tempfile.TemporaryDirectory() as tmpdirname:
            mp.spawn(
                worker,
                args=(world_size, args, tmpdirname, scale_val), 
                nprocs=world_size,
                join=True
            )

            print(f"\nCalculating FID for VAE_SCALE {scale_val}...")
            fid = calculate_fid_given_paths(
                ["VIRTUAL_imagenet256_labeled.npz", tmpdirname],
                batch_size=256,
                device="cuda",
                dims=2048,
            )
            print(f">>> VAE_SCALE {scale_val} FID: {fid}\n")
            fid_results[scale_val] = fid
    
    print("\n" + "="*50)
    print("                FINAL FID RESULTS")
    print("="*50)
    for s, f in fid_results.items():
        print(f"VAE_SCALE {s:4.1f} | FID: {f:.4f}")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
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