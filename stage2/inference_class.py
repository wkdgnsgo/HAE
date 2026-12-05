import torch
import torch.nn.functional as F
import argparse
import os
import cv2
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "7"
os.environ["TRITON_CACHE_DIR"] = "/path/to/workspace/.triton_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/path/to/workspace/.torchinductor_cache"

from torchvision.utils import save_image, make_grid
from omegaconf import OmegaConf
from lightningdit import LightningDiT_models

from model import DinoAutoencoderV3_EarlyFusion
from samplers import riemannian_heun_sampler

def main(args):
    # ==========================================
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    os.makedirs(args.outdir, exist_ok=True)
    print(f"Starting VAE scale ablation inference. Output: {args.outdir}")

    # ==========================================
    # ==========================================
    config = OmegaConf.load(args.config)
    latent_size = args.image_size // 16
    
    print("Loading DiT Model...")
    model = LightningDiT_models[args.model](
        input_size=latent_size,
        num_classes=1000,
        use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024
    )
    
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if "ema" in ckpt:
        model.load_state_dict(ckpt["ema"], strict=True)
    else:
        model.load_state_dict(ckpt["model"], strict=True)
        
    model.eval().to(device)

    print("Loading DINO-VAE Model...")
    vae = DinoAutoencoderV3_EarlyFusion(
        decoder_cfg=config.decoder,
        dino_cfg=config.dino,
    )

    vae_state = torch.load(args.vae_ckpt, map_location='cpu', weights_only=False)
    vae.load_state_dict(vae_state, strict=True)
    vae.eval().to(device)

    # ==========================================
    # ==========================================
    
    TRAIN_RADIUS = 32.0 
    tiger_class = 207 # ImageNet 'tiger, Panthera tigris' class
    
    y = torch.tensor([tiger_class], device=device, dtype=torch.long)
    
    z = torch.randn(1, 1024, latent_size, latent_size, device=device)
    z = F.normalize(z, dim=1) * TRAIN_RADIUS
    
    print(f"Generating 1 Tiger image (Class: {tiger_class}) to test VAE scales...")

    # ==========================================
    # ==========================================
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16 if args.bf16 else torch.float32):
            generated_latent = riemannian_heun_sampler(
                model=model, 
                latents=z,
                y=y,
                timestep_shift=8,
                num_steps=args.num_steps, 
                heun=False,
            ).to(torch.float32)

    # ==========================================
    # ==========================================
    target_scales = [8.0, 10.0, 14.0, 18.0, 20.0]
    labels = ["(a)", "(b)", "(c)", "(d)", "(e)"]
    decoded_images_list = []

    print(f"Decoding with scales: {target_scales}")
    
    with torch.no_grad():
        for i, scale in enumerate(target_scales):
            proj_latent = F.normalize(generated_latent, dim=1) * scale
            decoded_img = vae.decode(proj_latent)
            decoded_img = torch.clamp(decoded_img, 0, 1).squeeze(0) # [3, H, W]
            
            # ---------------------------------------------------------
            # ---------------------------------------------------------
            img_np = (decoded_img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            
            h, w, c = img_np.shape
            pad_h = 45
            canvas = np.ones((h + pad_h, w, c), dtype=np.uint8) * 255
            canvas[:h, :w, :] = img_np
            
            text = labels[i] 
            font = cv2.FONT_HERSHEY_SIMPLEX 
            font_scale = 0.7
            thickness = 2
            
            text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
            text_x = (w - text_size[0]) // 2
            text_y = h + (pad_h + text_size[1]) // 2 - 5 
            
            cv2.putText(canvas, text, (text_x, text_y), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
            
            labeled_tensor = torch.from_numpy(canvas).permute(2, 0, 1).float() / 255.0
            decoded_images_list.append(labeled_tensor)

    grid_image = make_grid(decoded_images_list, nrow=len(target_scales), padding=4, pad_value=1.0)
    
    save_path = os.path.join(args.outdir, f"tiger_scale_ablation_seed{args.seed}.png")
    save_image(grid_image, save_path)
    
    print(f"Done. Scale comparison image saved: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="Path to DiT checkpoint (.pt)")
    parser.add_argument("--vae_ckpt", type=str, default="/path/to/data_root/dinov3_autoencoder/ema_model_step_43000.pt", help="Path to VAE checkpoint")
    parser.add_argument("--stats_path", type=str, default="stats_all_element.pt", help="Path to latent stats")
    parser.add_argument("--config", type=str, default="config_stage2.yaml", help="Path to config file")
    parser.add_argument("--outdir", type=str, default="inference_outputs", help="Directory to save images")
    parser.add_argument("--model", type=str, default="LightningDiT-XL/1", help="Model architecture")
    parser.add_argument("--image_size", type=int, default=256, help="Image size")
    parser.add_argument("--num_steps", type=int, default=50, help="Number of sampling steps")
    parser.add_argument("--cfg_scale", type=float, default=1.0, help="Classifier-free guidance scale")
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 for inference")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    main(args)