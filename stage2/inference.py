import torch
import torch.nn.functional as F
import argparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
os.environ["TRITON_CACHE_DIR"] = "/path/to/workspace/.triton_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/path/to/workspace/.torchinductor_cache"
from torchvision.utils import save_image
from omegaconf import OmegaConf
from lightningdit import LightningDiT_models
from safetensors.torch import load_file

from DDT import DDT_models
from model import DinoAutoencoderV3_EarlyFusion
from samplers import riemannian_heun_sampler

def main(args):
    # ==========================================
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    os.makedirs(args.outdir, exist_ok=True)
    print(f"Starting inference. Output: {args.outdir}")

    # ==========================================
    # ==========================================
    config = OmegaConf.load(args.config)
    latent_size = args.image_size // 16
    
    print("Loading DDT Model...")

    model = LightningDiT_models[args.model](
        input_size=latent_size,
        num_classes=1000,
        use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024
    )
    
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if "ema" in ckpt:
        model.load_state_dict(ckpt["ema"], strict=True)
        print("Loaded EMA weights.")
    else:
        model.load_state_dict(ckpt["model"], strict=True)
        print("No EMA weights found, loaded model weights.")
        
    model.eval().to(device)

    print("Loading DINO-VAE Model...")
    vae = DinoAutoencoderV3_EarlyFusion(
        decoder_cfg=config.decoder,
        dino_cfg=config.dino,
    )

    from safetensors.torch import load_file

    vae_state = torch.load(args.vae_ckpt, map_location='cpu', weights_only=False)
    vae.load_state_dict(vae_state, strict=True)
    vae.eval().to(device)

    stats = torch.load(args.stats_path)
    latent_std = stats['std'].to(device).view(1, 16, 16, 1024).permute(0, 3, 1, 2).contiguous()

    # ==========================================
    # ==========================================
    torch.manual_seed(args.seed)
    
    TRAIN_RADIUS = 32.0 
    time_dist_shift = 8
    
    if args.classes is None:
        classes = [207, 981, 985, 11, 817, 292, 404, 933]
    else:
        classes = args.classes
        
    num_samples = len(classes)
    y = torch.tensor(classes, device=device, dtype=torch.long)
    
    z = torch.randn(num_samples, 1024, latent_size, latent_size, device=device)
    z = F.normalize(z, dim=1) * TRAIN_RADIUS
    
    print(f"Generating {num_samples} images with labels: {classes}")

    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16 if args.bf16 else torch.float32):
            samples = riemannian_heun_sampler(
                model=model, 
                latents=z,
                y=y,
                timestep_shift=8,
                num_steps=args.num_steps, 
                heun=False,
            ).to(torch.float32)

    # ==========================================
    # ==========================================
    with torch.no_grad():
        proj_samples = F.normalize(samples, dim=1) * 14
        decoded_images = vae.decode(proj_samples)
        decoded_images = torch.clamp(decoded_images, 0, 1)

    for i, class_idx in enumerate(classes):
        img_path = os.path.join(args.outdir, f"sample_{i:02d}_class_{class_idx}.png")
        save_image(decoded_images[i], img_path)
        
    grid_path = os.path.join(args.outdir, f"grid_cfg{args.cfg_scale}_steps{args.num_steps}.png")
    save_image(decoded_images, grid_path, nrow=4, padding=2)
    


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="Path to DiT checkpoint (.pt)")
    parser.add_argument("--vae_ckpt", type=str, default="/path/to/data_root/dinov3_autoencoder/output_gan_tau55/ema_model_step_5600.pt", help="Path to VAE checkpoint")
    parser.add_argument("--stats_path", type=str, default="stats_all_element.pt", help="Path to latent stats")
    parser.add_argument("--config", type=str, default="config_stage2.yaml", help="Path to config file")
    parser.add_argument("--outdir", type=str, default="inference_outputs", help="Directory to save images")
    
    parser.add_argument("--model", type=str, default="LightningDiT-XL/1", help="Model architecture")
    parser.add_argument("--image_size", type=int, default=256, help="Image size")
    parser.add_argument("--num_steps", type=int, default=50, help="Number of sampling steps")
    parser.add_argument("--cfg_scale", type=float, default=1.0, help="Classifier-free guidance scale")
    parser.add_argument("--apply_cfgpp", action="store_true", help="Use CFG++ logic in sampler")
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 for inference")
    
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--classes", type=int, nargs="+", default=None, help="List of class labels to generate")
    
    args = parser.parse_args()
    main(args)