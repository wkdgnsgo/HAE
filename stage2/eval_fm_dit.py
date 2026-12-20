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

from lightningdit import LightningDiT_models
from model import DinoAutoencoderV3_EarlyFusion
from utils import save_images
from samplers import euler_sampler
from pytorch_fid.fid_score import calculate_fid_given_paths

torch.set_float32_matmul_precision('high')


@torch.no_grad()
def generate_samples(model, vae, labels_to_generate, image_size, batch_size, device, out_dir, global_start_idx, latent_mean, latent_std):
    """
    Args:
        labels_to_generate (Tensor): class labels this GPU generates (1D tensor)
    """
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    vae.eval()

    num_steps = 50
    num_samples = len(labels_to_generate)
    time_dist_shift = 8.0

    for i in tqdm(range(0, num_samples, batch_size), desc=f"Sampling @ {out_dir}"):
        b = min(batch_size, num_samples - i)
        
        z = torch.randn(b, 1024, image_size // 16, image_size // 16, device=device)
        y = labels_to_generate[i : i + b].to(device)

        samples = euler_sampler(
            model=model,
            latents=z,
            y=y,
            num_steps=num_steps,
            timestep_shift=time_dist_shift,
        ).to(torch.float32)

        mean_view = latent_mean.transpose(1, 2).reshape(1, 1024, 16, 16).to(device)
        std_view = latent_std.transpose(1, 2).reshape(1, 1024, 16, 16).to(device)

        samples_final = samples * std_view + mean_view
        samples_final = samples_final.to(torch.float32)
        
        imgs = (vae.decode(samples_final)).clamp(0, 1).cpu()
        save_images(imgs, out_dir, start_idx=global_start_idx+i)


def worker(rank, world_size, args, out_dir):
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

    stats = torch.load("stats_all_element.pt", map_location="cpu")
    latent_mean = stats['mean'].view(1, 256, 1024)
    latent_std = stats['std'].view(1, 256, 1024)

    num_classes = 1000
    samples_per_class = 50
    total_samples = num_classes * samples_per_class # 50000
    
    all_labels_global = torch.arange(num_classes).repeat_interleave(samples_per_class)
    
    samples_per_gpu = total_samples // world_size
    rem = total_samples % world_size
    
    local_num_samples = samples_per_gpu + (1 if rank < rem else 0)
    global_start_idx = samples_per_gpu * rank + min(rank, rem)
    
    my_labels = all_labels_global[global_start_idx : global_start_idx + local_num_samples]

    print(f"[Rank {rank}] Generating {local_num_samples} samples (Indices {global_start_idx}~{global_start_idx+local_num_samples})")

    generate_samples(
        model=model,
        vae=vae,
        labels_to_generate=my_labels,
        image_size=args.image_size,
        batch_size=args.batch_size,
        device=device,
        out_dir=out_dir,
        global_start_idx=global_start_idx,
        latent_mean=latent_mean,
        latent_std=latent_std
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
    
    with tempfile.TemporaryDirectory() as tmpdirname:
        mp.spawn(
            worker,
            args=(world_size, args, tmpdirname),
            nprocs=world_size,
            join=True
        )

        print("Calculating FID...")
        fid = calculate_fid_given_paths(
            ["VIRTUAL_imagenet256_labeled.npz", tmpdirname],
            batch_size=256,
            device="cuda",
            dims=2048,
        )
        print("FID:", fid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--config", type=str, default="config_stage2.yaml")
    parser.add_argument("--results-dir", type=str, default="fid_eval")
    parser.add_argument("--model", type=str, default="LightningDiT-XL/1")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-samples", type=int, default=50000)

    parser.add_argument("--num-gpus", type=int, default=4, help="default: use all visible GPUs")
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    main(args)