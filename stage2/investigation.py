import torch
import torch.nn.functional as F
import math
from utils import load_imagenet_dataloader, center_crop_arr
from torchvision import transforms
from omegaconf import OmegaConf
from DDT import DDT_models
from model import DinoAutoencoderV3_EarlyFusion
from torchvision.utils import make_grid
import os
from torchvision.utils import save_image

@torch.no_grad()
def evaluate_trajectory_and_scale(model, vae, val_loader, device, target_t=0.5, shift_val=8.0):
    """
    1. Take 8 images from val_loader and denoise from the target point (t=0.95)
    2. Compare magnitudes against the raw latent for VAE scales 14, 15 and 16
    """
    model.eval()
    vae.eval()
    
    TRAIN_SCALE = 32.0
    num_steps = 50
    
    # ==========================================================
    # ==========================================================
    batch = next(iter(val_loader))
    image = batch['image'][:8].to(device)
    y = batch['label'][:8].to(device)
    B = image.shape[0]

    # ==========================================================
    # ==========================================================
    encoded_out = vae.encode(image)
    if isinstance(encoded_out, dict):
        x_raw = encoded_out['patch_tokens']
    else:
        x_raw = encoded_out
        
    x0_raw = x_raw.reshape(B, 16, 16, 1024).permute(0, 3, 1, 2).contiguous()
    
    x0_proj = F.normalize(x0_raw, p=2, dim=1) * TRAIN_SCALE

    # ==========================================================
    # ==========================================================
    linear_t = torch.linspace(0, 1, num_steps + 1, device=device)
    shifted_t = (shift_val * linear_t) / (1 + (shift_val - 1) * linear_t)
    t_steps = shifted_t.flip(0)  # 1.0 -> 0.0

    idx = torch.argmin(torch.abs(t_steps - target_t))
    start_t = t_steps[idx]

    # ==========================================================
    # ==========================================================
    x1 = torch.randn_like(x0_proj)
    x1 = F.normalize(x1, p=2, dim=1) * TRAIN_SCALE

    half_pi = math.pi / 2.0
    theta_start = start_t * half_pi
    z = torch.cos(theta_start) * x0_proj + torch.sin(theta_start) * x1

    # ==========================================================
    # ==========================================================
    for i in range(idx, num_steps):
        t_curr = t_steps[i]
        t_next = t_steps[i+1]
        
        t_batch = torch.full((B,), t_curr, device=device)
        d_cur = model(z, t_batch, y)
        if isinstance(d_cur, tuple): d_cur = d_cur[0]

        # Tangent Projection
        unit_z = F.normalize(z, dim=1)
        d_radial = torch.sum(d_cur * unit_z, dim=1, keepdim=True) * unit_z
        d_tangent = d_cur - d_radial

        dt = t_next - t_curr 
        velocity_norm = torch.norm(d_tangent, dim=1, keepdim=True)
        theta_step = dt * velocity_norm / TRAIN_SCALE 
        tangent_direction = F.normalize(d_tangent, dim=1)
        
        z = torch.cos(theta_step) * z + torch.sin(theta_step) * tangent_direction * TRAIN_SCALE

    # ==========================================================
    # ==========================================================
    cos_sim = F.cosine_similarity(x0_raw, z, dim=1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    angle_error_deg = math.degrees(torch.acos(cos_sim).mean().item())

    mag_x0_raw = torch.norm(x0_raw, p=2, dim=1)
    mag_x0_proj = torch.norm(x0_proj, p=2, dim=1)

    print(f"\n[{start_t.item():.3f} -> 0.0] Trajectory Tracking Results")
    print(f"▶ Average Angle Error: {angle_error_deg:.2f}°")
    print(f"▶ Target x0_raw Avg Magnitude: {mag_x0_raw.mean().item():.2f}")
    print("-" * 50)

    vae_scales = [14.0, 15.0, 16.0]
    for scale in vae_scales:
        z_scaled = F.normalize(z, dim=1) * scale
        mag_z_scaled = torch.norm(z_scaled, p=2, dim=1)

        diff_vs_raw = torch.abs(mag_z_scaled - mag_x0_raw).mean().item()
        
        diff_vs_proj = torch.abs(mag_z_scaled - mag_x0_proj).mean().item()

        print(f" [VAE Scale {scale}]")
        print(f"   - Error vs Raw Latent: {diff_vs_raw:.4f}")
        print(f"   - Error vs Proj (32) : {diff_vs_proj:.4f}")

    from torchvision.utils import save_image
    import os
    
    optimal_scale = mag_x0_raw.mean().item()
    z_for_decode = F.normalize(z, dim=1) * 14
    
    vae.decoder.to(device)
    pred_images = vae.decode(z_for_decode)
    
    gt_recon_images = vae.decode(x0_raw) 
    vae.decoder.cpu()
    
    pred_images = torch.clamp(pred_images, 0, 1)
    gt_recon_images = torch.clamp(gt_recon_images, 0, 1)
    
    comparison_grid = torch.cat([gt_recon_images, pred_images], dim=0)
    
    save_dir = "eval_trajectory_samples"
    os.makedirs(save_dir, exist_ok=True)
    
    save_path = os.path.join(save_dir, f"traj_{start_t.item():.3f}_ang{angle_error_deg:.1f}.jpg")
    
    save_image(comparison_grid, save_path, nrow=B, padding=2)
    print(f"▶ Saved Visual Comparison to: {save_path} (Top: GT, Bottom: Pred)")


    return angle_error_deg


@torch.no_grad()
def log_decoder_tau_sweep(model, vae, val_loader, device, step):
    model.eval()
    vae.eval()
    
    batch = next(iter(val_loader))
    real_img = batch['image'][0:1].to(device) # (1, 3, H, W)
    
    clean_tokens = vae.encode(real_img)['patch_tokens']
    B, N, C = clean_tokens.shape
    H = W = int(N**0.5)
    latent_clean = clean_tokens.permute(0, 2, 1).contiguous().reshape(B, C, H, W)
    
    OPTIMAL_SCALE = 14.0
    latent_proj = F.normalize(latent_clean, p=2, dim=1) * OPTIMAL_SCALE
    
    tau_values = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
    reconstructed_images = [real_img]
    
    for tau in tau_values:
        noise = torch.randn_like(latent_proj)
        latent_noisy = latent_proj + tau * noise
        
        recon = vae.decode(latent_noisy).clamp(0, 1)
        reconstructed_images.append(recon)
        
    sweep_tensor = torch.cat(reconstructed_images, dim=0)
    grid = make_grid(sweep_tensor, nrow=len(tau_values)+1, padding=2)
    
    save_dir = "eval_decoder_sweep"
    os.makedirs(save_dir, exist_ok=True)
    
    save_path = os.path.join(save_dir, f"tau_sweep_step_{step:07d}.jpg")
    
    save_image(sweep_tensor, save_path, nrow=len(tau_values)+1, padding=2)
    
    print(f"▶ Saved Decoder Tau Sweep to: {save_path}")

def main():
    latent_size = 256 // 16
    config = OmegaConf.load('config_stage2.yaml')
    
    model_20e = DDT_models['DDT-XL/1'](
        input_size=latent_size,
        num_classes=1000,
        use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024
    )

    model_80e = DDT_models['DDT-XL/1'](
        input_size=latent_size,
        num_classes=1000,
        use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024
    )

    vae = DinoAutoencoderV3_EarlyFusion(
        decoder_cfg=config.decoder,
        dino_cfg=config.dino,
    )

    vae_state = torch.load("/path/to/data_root/dinov3_autoencoder/ema_model_step_20000.pt", map_location='cpu', weights_only=False) 
    vae.load_state_dict(vae_state, strict=True)
    vae.to('cuda')

    transform = transforms.Compose([
        transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

    train_loader, val_loader = load_imagenet_dataloader(
        dataset_name=config.dataset.name,
        batch_size=16,
        transform=transform,
        num_workers=config.training.num_workers
    )

    ckpt = torch.load("/path/to/data_root/dinov3_autoencoder/dit_results/009-DDT-XL-1-riemann/checkpoints/0000020.pt", map_location="cpu", weights_only=False)
    model_80e.load_state_dict(ckpt["ema"], strict=True)

    evaluate_trajectory_and_scale(model_80e.to("cuda"), vae, val_loader, "cuda")
    

if __name__ == '__main__':
    main()