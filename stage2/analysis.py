import torch
import torch.nn.functional as F
import math
import os
import argparse
from omegaconf import OmegaConf
from tqdm import tqdm

from DDT import DDT_models
from model import DinoAutoencoderV3_EarlyFusion
from utils import load_imagenet_dataloader
from torchvision import transforms

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ==========================================
    # ==========================================
    config = OmegaConf.load(args.config)
    latent_size = args.image_size // 16
    
    print("Loading DDT Model...")
    model = DDT_models[args.model](
        input_size=latent_size, num_classes=1000,
        use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024
    )
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("ema", ckpt.get("model")), strict=True)
    model.eval().to(device)

    print("Loading DINO-VAE Model...")
    vae = DinoAutoencoderV3_EarlyFusion(decoder_cfg=config.decoder, dino_cfg=config.dino)
    from safetensors.torch import load_file
    vae.load_state_dict(torch.load(args.vae_ckpt, map_location="cpu", weights_only=False), strict=True)
    vae.eval().to(device)

    # ==========================================
    # ==========================================
    imagenet_norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    _, val_loader = load_imagenet_dataloader(
        dataset_name=config.dataset.name, batch_size=5, num_workers=4
    )
    
    batch = next(iter(val_loader))
    images = batch['image'][:5].to(device)
    labels = batch['label'][:5].to(device)
    images_norm = imagenet_norm(images)

    # ==========================================
    # ==========================================
    print("\n" + "="*50)
    print(" [Analysis 1] Raw latent norm")
    print("="*50)
    
    with torch.no_grad():
        encoded_out = vae.encode(images_norm)
        patch_tokens = encoded_out['patch_tokens']
        B, N, C = patch_tokens.shape
        H = W = int(math.sqrt(N))
        raw_latent = patch_tokens.permute(0, 2, 1).contiguous().reshape(B, C, H, W)
        
        raw_magnitudes = torch.norm(raw_latent, p=2, dim=1) # Shape: (B, H, W)
        
        for i in range(B):
            m_mean = raw_magnitudes[i].mean().item()
            m_std = raw_magnitudes[i].std().item()
            m_min = raw_magnitudes[i].min().item()
            m_max = raw_magnitudes[i].max().item()
            print(f"Image {i+1} | Mean: {m_mean:.2f} | Std: {m_std:.2f} | Min: {m_min:.2f} | Max: {m_max:.2f}")

        unit_x = raw_latent / raw_magnitudes.unsqueeze(1).clamp(min=1e-6)
        clean_latent = unit_x * 32.0

    # ==========================================
    # ==========================================
    alpha = 8.0
    steps = 50
    t_linear = torch.linspace(1, 0, steps + 1, device=device)
    t_shifted = (alpha * t_linear) / (1 + (alpha - 1) * t_linear)
    
    target_t = 0.95
    start_idx = (torch.abs(t_shifted - target_t)).argmin().item()
    t_start = t_shifted[start_idx]
    
    print(f"\nTarget t: {target_t} -> selected time-shifted t: {t_start.item():.4f} (Step {start_idx}/{steps})")

    noise = torch.randn_like(unit_x)
    unit_noise = F.normalize(noise, dim=1)
    
    cos_omega = torch.clamp(torch.sum(unit_x * unit_noise, dim=1, keepdim=True), -1 + 1e-5, 1 - 1e-5)
    omega = torch.acos(cos_omega)
    sin_omega = torch.sin(omega)
    
    noisy_unit = (torch.sin((1 - t_start) * omega) / sin_omega) * unit_x + \
                 (torch.sin(t_start * omega) / sin_omega) * unit_noise
    z = noisy_unit * 32.0

    # ==========================================
    # 5. Denoising Loop (Projected Euler)
    # ==========================================
    print("\nDenoising...")
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16 if args.bf16 else torch.float32):
            for i in tqdm(range(start_idx, steps)):
                t_cur = t_shifted[i]
                t_next = t_shifted[i+1]
                t_batch = torch.full((B,), t_cur, device=device)
                
                v_pred = model(z, t_batch, labels)
                if isinstance(v_pred, tuple): v_pred = v_pred[0]

                # Tangent Projection
                unit_z = F.normalize(z, dim=1)
                v_radial = torch.sum(v_pred * unit_z, dim=1, keepdim=True) * unit_z
                v_tangent = v_pred - v_radial

                dt = t_next - t_cur
                theta = dt * torch.norm(v_tangent, dim=1, keepdim=True) / 32.0
                tangent_dir = F.normalize(v_tangent, dim=1)

                z = torch.cos(theta) * z + torch.sin(theta) * tangent_dir * 32.0
                    
    denoised_latent = z

    # ==========================================
    # ==========================================
    print("\n" + "="*50)
    print(" [Analysis 2] Angular error between original and denoised latents (degrees)")
    print("="*50)
    
    unit_orig = F.normalize(clean_latent, dim=1)
    unit_den = F.normalize(denoised_latent, dim=1)
    
    cos_sim = torch.sum(unit_orig * unit_den, dim=1) # Shape: (B, H, W)
    cos_sim = torch.clamp(cos_sim, -1.0, 1.0)
    angle_diff_rad = torch.acos(cos_sim)
    angle_diff_deg = angle_diff_rad * (180.0 / math.pi)

    global_mean = angle_diff_deg.mean().item()
    global_max = angle_diff_deg.max().item()

    for i in range(B):
        a_mean = angle_diff_deg[i].mean().item()
        a_std = angle_diff_deg[i].std().item()
        a_max = angle_diff_deg[i].max().item()
        print(f"Image {i+1} | mean error: {a_mean:.2f}° | max error: {a_max:.2f}° | Std: {a_std:.2f}°")
        
    print("-" * 50)
    print(f"[Overall] Global mean: {global_mean:.2f}° | global max: {global_max:.2f}°")
    
    channel_diff = torch.abs(unit_orig - unit_den).mean(dim=(0, 2, 3))
    print(f"Mean per-channel deviation: {channel_diff.mean().item():.4f}")

    print("\n" + "="*50)
    print(" [Save] Decoding and saving visualizations...")
    print("="*50)
    
    os.makedirs("analysis_results", exist_ok=True)
    
    with torch.no_grad():
        recon_clean = vae.decode(clean_latent).clamp(0, 1)
        recon_denoised = vae.decode(denoised_latent).clamp(0, 1)
        
        # mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
        inv_mean = torch.tensor([-0.485/0.229, -0.456/0.224, -0.406/0.225], device=device).view(1, 3, 1, 1)
        inv_std = torch.tensor([1/0.229, 1/0.224, 1/0.225], device=device).view(1, 3, 1, 1)
        real_imgs = ((images_norm - inv_mean) / inv_std).clamp(0, 1)

        max_deg_for_vis = 90.0 
        error_map_gray = (angle_diff_deg / max_deg_for_vis).clamp(0, 1).unsqueeze(1) # (B, 1, H, W)
        
        error_map_large = F.interpolate(error_map_gray, size=(args.image_size, args.image_size), mode='nearest')
        error_map_rgb = error_map_large.repeat(1, 3, 1, 1)
        
        comparison_tensor = torch.cat([
            real_imgs,
            recon_clean,
            recon_denoised,
            error_map_rgb
        ], dim=0)
        
        from torchvision.utils import save_image
        save_path = os.path.join("analysis_results", f"latent_error_analysis_t{target_t}.png")
        save_image(comparison_tensor, save_path, nrow=B, padding=2, normalize=False)
        
        print(f"Saved visualization: {save_path}")
        print("   (columns: ground truth, clean reconstruction, DiT reconstruction, error heat map)")
        print("   Brighter regions of the heat map have larger angular error.")

    # ==========================================
    # ==========================================
    print("\n" + "="*50)
    print(" [Analysis 3] Angular discontinuity between neighbouring patches")
    print("="*50)
    
    # angle_diff_deg Shape: (B, 16, 16)
    for i in range(B):
        err_map = angle_diff_deg[i]
        
        diff_x = torch.abs(err_map[:, 1:] - err_map[:, :-1])
        diff_y = torch.abs(err_map[1:, :] - err_map[:-1, :])
        
        max_jump_x = diff_x.max().item()
        max_jump_y = diff_y.max().item()
        max_cliff = max(max_jump_x, max_jump_y)
        
        flat_err = err_map.flatten()
        sorted_err, _ = torch.sort(flat_err)
        
        bottom_80_mean = sorted_err[:int(256 * 0.8)].mean().item()
        top_5_mean = sorted_err[int(256 * 0.95):].mean().item()
        
        print(f"[Image {i+1}]")
        print(f"  max angle between adjacent patches: {max_cliff:.2f}°")
        print(f"  mean error, bottom 80% of patches: {bottom_80_mean:.2f}°")
        print(f"  mean error, top 5% of patches: {top_5_mean:.2f}°")
        print(f"  top / bottom ratio: {top_5_mean / bottom_80_mean:.1f}x\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--vae_ckpt", type=str, default="/path/to/data_root/dinov3_newautoencoder/output_gan_new/ema_model_step_1000.pt")
    parser.add_argument("--config", type=str, default="config_stage2.yaml")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--model", type=str, default="DDT-XL/1")
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    main(args)