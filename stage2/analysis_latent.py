import torch
import torch.nn.functional as F
import math
import os
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchvision import transforms

from lightningdit import LightningDiT_models
from model import DinoAutoencoderV3_EarlyFusion
from utils import load_imagenet_dataloader
from omegaconf import OmegaConf

def get_gt_images_from_loader(val_loader, device, target_class=207, num_images=50):
    gt_images = []
    count = 0
    print(f" - searching val_loader for class {target_class}...")
    for batch in tqdm(val_loader, desc="Searching GT", leave=False):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        mask = (labels == target_class)
        valid_images = images[mask]
        
        if valid_images.size(0) > 0:
            gt_images.append(valid_images)
            count += valid_images.size(0)
        if count >= num_images:
            break
            
    gt_images = torch.cat(gt_images, dim=0)[:num_images]
    return gt_images

def generate_images(model, vae, device, batch_size=10, num_batches=5, class_idx=207):
    gen_images_norm_list = []
    imagenet_norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    alpha, steps = 8.0, 50
    t_linear = torch.linspace(1, 0, steps + 1, device=device)
    t_shifted = (alpha * t_linear) / (1 + (alpha - 1) * t_linear)

    print(f"\n[Generating] class: {class_idx} | {batch_size * num_batches} images")
    with torch.no_grad():
        for b in range(num_batches):
            labels = torch.full((batch_size,), class_idx, device=device, dtype=torch.long)
            z = torch.randn(batch_size, 1024, 16, 16, device=device)
            z = F.normalize(z, dim=1) * 32.0

            for i in tqdm(range(steps), desc=f"Batch {b+1}/{num_batches}", leave=False):
                t_cur, t_next = t_shifted[i], t_shifted[i+1]
                t_batch = torch.full((batch_size,), t_cur, device=device)
                
                v_pred = model(z, t_batch, labels)
                if isinstance(v_pred, tuple): v_pred = v_pred[0]

                unit_z = F.normalize(z, dim=1)
                v_radial = torch.sum(v_pred * unit_z, dim=1, keepdim=True) * unit_z
                v_tangent = v_pred - v_radial

                dt = t_next - t_cur
                theta = dt * torch.norm(v_tangent, dim=1, keepdim=True) / 32.0
                tangent_dir = F.normalize(v_tangent, dim=1)

                z = torch.cos(theta) * z + torch.sin(theta) * tangent_dir * 32.0
                
            recon_imgs = vae.decode(z).clamp(0, 1)
            gen_images_norm_list.append(imagenet_norm(recon_imgs))

    return torch.cat(gen_images_norm_list, dim=0)

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = OmegaConf.load(args.config)
    
    print("==========================================")
    print(" 1. Loading models and data")
    print("==========================================")
    vae = DinoAutoencoderV3_EarlyFusion(decoder_cfg=config.decoder, dino_cfg=config.dino)
    vae.load_state_dict(torch.load(args.vae_ckpt, map_location="cpu", weights_only=False), strict=True)
    vae.eval().to(device)
    
    latent_size = args.image_size // 16
    model = LightningDiT_models[args.model](
        input_size=latent_size, num_classes=1000,
        use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024
    )
    ckpt = torch.load(args.dit_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("ema", ckpt.get("model")), strict=True)
    model.eval().to(device)

    _, val_loader = load_imagenet_dataloader(dataset_name=config.dataset.name, batch_size=32, num_workers=4)
    imagenet_norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    
    raw_gt_images = get_gt_images_from_loader(val_loader, device, target_class=207, num_images=50)
    gt_images_norm = imagenet_norm(raw_gt_images)
    gen_images_norm = generate_images(model, vae, device, batch_size=10, num_batches=5, class_idx=207)

    print("\n==========================================")
    print(" 2. Patch-wise angular error")
    print("==========================================")
    with torch.no_grad():
        gt_out = vae.encode(gt_images_norm)['patch_tokens']
        gen_out = vae.encode(gen_images_norm)['patch_tokens']
        
        B, N, C = gt_out.shape
        H = W = int(math.sqrt(N))
        
        latent_gt = gt_out.permute(0, 2, 1).contiguous().reshape(B, C, H, W) 
        latent_gen = gen_out.permute(0, 2, 1).contiguous().reshape(B, C, H, W)

        unit_gt = F.normalize(latent_gt, dim=1)
        unit_gen = F.normalize(latent_gen, dim=1)
        
        cos_sim_patch = torch.sum(unit_gt * unit_gen, dim=1).clamp(-1.0, 1.0) # (50, 16, 16)
        angle_diff_patch = torch.acos(cos_sim_patch) * (180.0 / math.pi)

    patch_angle_mean = angle_diff_patch.mean(dim=0) # (16, 16)
    patch_angle_std = angle_diff_patch.std(dim=0)   # (16, 16)

    print(f"[Patch-wise angular error]")
    print(f" - mean error: {patch_angle_mean.mean().item():.2f}°")
    print(f" - max patch error: {patch_angle_mean.max().item():.2f}°")
    print(f" - min patch error: {patch_angle_mean.min().item():.2f}°")

    print("\n==========================================")
    print(" 3. Channel-wise activation direction")
    print("==========================================")
    
    flat_gt_c = latent_gt.permute(1, 0, 2, 3).reshape(C, -1) # (1024, 12800)
    flat_gen_c = latent_gen.permute(1, 0, 2, 3).reshape(C, -1) # (1024, 12800)
    
    unit_gt_c = F.normalize(flat_gt_c, dim=1)
    unit_gen_c = F.normalize(flat_gen_c, dim=1)
    
    cos_sim_channel = torch.sum(unit_gt_c * unit_gen_c, dim=1).clamp(-1.0, 1.0) # (1024,)
    angle_diff_channel = torch.acos(cos_sim_channel) * (180.0 / math.pi)
    
    print(f"[Channel-wise angular error]")
    print(f" - mean channel angle difference: {angle_diff_channel.mean().item():.2f}°")
    print(f" - max channel error: {angle_diff_channel.max().item():.2f}°")
    print(f" - channels above 30 degrees: {(angle_diff_channel > 30.0).sum().item()} / 1024")

    print("\n==========================================")
    print(" 4. Saving visualizations")
    print("==========================================")
    os.makedirs("analysis_results", exist_ok=True)
    
    plt.figure(figsize=(6, 5))
    im = plt.imshow(patch_angle_mean.cpu().numpy(), cmap='hot', vmin=0)
    plt.title("Spatial Angular Error (Degrees)")
    plt.colorbar(im, label="Degrees")
    patch_path = "analysis_results/patch_angle_error_heatmap.png"
    plt.savefig(patch_path)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(angle_diff_channel.cpu().numpy(), bins=50, color='purple', alpha=0.7)
    plt.title("Channel-wise Angular Error Distribution")
    plt.xlabel("Angle Difference (Degrees)")
    plt.ylabel("Number of Channels")
    plt.axvline(angle_diff_channel.mean().item(), color='red', linestyle='dashed', linewidth=2, label='Mean')
    plt.legend()
    channel_path = "analysis_results/channel_angle_error_hist.png"
    plt.savefig(channel_path)
    plt.close()

    print(f"Saved visualizations:")
    print(f"  - patch heat map: {patch_path}")
    print(f"  - channel histogram: {channel_path}")
    print("==========================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae_ckpt", type=str, required=True)
    parser.add_argument("--dit_ckpt", type=str, required=True)
    parser.add_argument("--config", type=str, default="config_stage2.yaml")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--model", type=str, default="LightningDiT-XL/1")
    args = parser.parse_args()
    main(args)