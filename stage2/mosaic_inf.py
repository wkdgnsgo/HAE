import torch
import torch.nn.functional as F
import argparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["TRITON_CACHE_DIR"] = "/path/to/workspace/.triton_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/path/to/workspace/.torchinductor_cache"

from torchvision.utils import save_image
import torchvision.transforms as T
from PIL import Image
from omegaconf import OmegaConf

from lightningdit import LightningDiT_models
from safetensors.torch import load_file

from DDT import DDT_models
from model import DinoAutoencoderV3_EarlyFusion
from samplers import riemannian_heun_sampler

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    os.makedirs(args.outdir, exist_ok=True)
    print(f"Starting inference. Output: {args.outdir}")

    config = OmegaConf.load(args.config)
    latent_size = args.image_size // 16
    
    # ------------------------------------------
    # ------------------------------------------
    print(f"Loading Strong Model ({args.model})...")
    model = LightningDiT_models[args.model](
        input_size=latent_size, num_classes=1000,
        use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024
    )
    
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if "ema" in ckpt:
        model.load_state_dict(ckpt["ema"], strict=True)
    else:
        model.load_state_dict(ckpt["model"], strict=True)
    model.eval().to(device)

    # ------------------------------------------
    # ------------------------------------------
    print(f"Loading Weak Model ({args.weak_model}) for Auto-Guidance...")
    weak_model = LightningDiT_models[args.weak_model](
        input_size=latent_size, num_classes=1000,
        use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024
    )
    
    weak_ckpt = torch.load(args.weak_ckpt, map_location="cpu", weights_only=False)
    if "ema" in weak_ckpt:
        weak_model.load_state_dict(weak_ckpt["ema"], strict=True)
    else:
        weak_model.load_state_dict(weak_ckpt["model"], strict=True)
    weak_model.eval().to(device)

    # ------------------------------------------
    # ------------------------------------------
    print("Loading DINO-VAE Model...")
    vae = DinoAutoencoderV3_EarlyFusion(decoder_cfg=config.decoder, dino_cfg=config.dino)
    vae_state = torch.load(args.vae_ckpt, map_location='cpu', weights_only=False)
    vae.load_state_dict(vae_state, strict=True)
    vae.eval().to(device)

    # ==========================================
    # ==========================================
    TRAIN_RADIUS = 32.0 
    
    TARGET_TOTAL = 28
    
    if args.classes is None:
        classes = [928] * TARGET_TOTAL
    else:
        classes = args.classes
        if len(classes) < TARGET_TOTAL:
            classes = (classes * (TARGET_TOTAL // len(classes) + 1))[:TARGET_TOTAL]
        elif len(classes) > TARGET_TOTAL:
            classes = classes[:TARGET_TOTAL]
            
    y = torch.tensor(classes, device=device, dtype=torch.long)
    z = torch.randn(TARGET_TOTAL, 1024, latent_size, latent_size, device=device)
    z = F.normalize(z, dim=1) * TRAIN_RADIUS
    
    print(f"Generating {TARGET_TOTAL} images...")

    # ==========================================
    # ==========================================
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16 if args.bf16 else torch.float32):
            samples = riemannian_heun_sampler(
                model=model, latents=z, y=y,
                weak_model=weak_model, ag_scale=args.ag_scale,  
                timestep_shift=8, num_steps=args.num_steps, heun=False,              
            ).to(torch.float32)

        proj_samples = F.normalize(samples, dim=1) * 14
        decoded_images = vae.decode(proj_samples)
        decoded_images = torch.clamp(decoded_images, 0, 1)

    # ==========================================
    # ==========================================
    to_pil = T.ToPILImage()
    pil_images = [to_pil(img) for img in decoded_images]
    
    base_size = args.image_size // 2
    
    canvas_w = 7 * base_size
    canvas_h = 16 * base_size
    canvas = Image.new('RGB', (canvas_w, canvas_h), (255, 255, 255))
    
    col1_size = 4 * base_size
    for i in range(4):
        img = pil_images[i].resize((col1_size, col1_size), Image.LANCZOS)
        canvas.paste(img, (0, i * col1_size))
        
    col2_size = 2 * base_size
    for i in range(8):
        img = pil_images[4 + i].resize((col2_size, col2_size), Image.LANCZOS)
        canvas.paste(img, (col1_size, i * col2_size))
        
    col3_size = 1 * base_size
    for i in range(16):
        img = pil_images[12 + i].resize((col3_size, col3_size), Image.LANCZOS)
        canvas.paste(img, (col1_size + col2_size, i * col3_size))

    for i, class_idx in enumerate(classes):
        img_path = os.path.join(args.outdir, f"sample_{i:02d}_class_{class_idx}.png")
        save_image(decoded_images[i], img_path)

    mosaic_path = os.path.join(args.outdir, f"custom_mosaic_16rows_ag{args.ag_scale}.png")
    canvas.save(mosaic_path)
    
    print(f"Done. Mosaic saved to {mosaic_path}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--weak_ckpt", type=str, default="/path/to/data_root/dinov3_autoencoder/dit_results/035-LightningDiT-S-1-riemann/checkpoints/0000020_ema0995.pt", help="Path to Weak DiT checkpoint (.pt)")
    parser.add_argument("--weak_model", type=str, default="LightningDiT-S/1", help="Weak Model architecture")
    parser.add_argument("--ag_scale", type=float, default=1.4, help="Auto-Guidance scale")
    
    parser.add_argument("--ckpt", type=str, required=True, help="Path to Strong DiT checkpoint (.pt)")
    parser.add_argument("--vae_ckpt", type=str, default="/path/to/data_root/dinov3_autoencoder/ema_model_step_43000.pt", help="Path to VAE checkpoint")
    parser.add_argument("--stats_path", type=str, default="stats_all_element.pt", help="Path to latent stats")
    parser.add_argument("--config", type=str, default="config_stage2.yaml", help="Path to config file")
    parser.add_argument("--outdir", type=str, default="inference_outputs", help="Directory to save images")
    
    parser.add_argument("--model", type=str, default="LightningDiT-XL/1", help="Strong Model architecture")
    parser.add_argument("--image_size", type=int, default=256, help="Image size")
    parser.add_argument("--num_steps", type=int, default=50, help="Number of sampling steps")
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 for inference")
    
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--classes", type=int, nargs="+", default=None, help="class IDs to generate (a single ID still produces 28 images)")
    
    args = parser.parse_args()
    main(args)