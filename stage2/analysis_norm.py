import torch
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt
import os
import argparse
from tqdm import tqdm
from omegaconf import OmegaConf

from lightningdit import LightningDiT_models
from model import DinoAutoencoderV3_EarlyFusion
from utils import load_imagenet_dataloader
from torchvision import transforms

def get_shifted_time(t, alpha=8.0):
    return (alpha * t) / (1 + (alpha - 1) * t)

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = OmegaConf.load(args.config)
    RADIUS = 32.0
    TARGET_CLASS = 207  # Golden Retriever
    NUM_SAMPLES = 50
    
    print("==========================================")
    print(" 1. Loading models...")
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
    model.load_state_dict(torch.load(args.dit_ckpt, map_location="cpu", weights_only=False).get("ema", {}), strict=False)
    model.eval().to(device)

    print("==========================================")
    print(f" 2. Collecting {NUM_SAMPLES} real samples...")
    print("==========================================")
    transform = transforms.Compose([
        transforms.Resize(args.image_size),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])
    _, val_loader = load_imagenet_dataloader(dataset_name=config.dataset.name, batch_size=32, transform=transform, num_workers=4)
    
    real_latents = []
    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            mask = (labels == TARGET_CLASS)
            if mask.sum() > 0:
                goldens = images[mask]
                enc_out = vae.encode(goldens)['patch_tokens']
                B_curr = enc_out.size(0)
                # (B, N, C) -> (B, C, H, W)
                enc_out = enc_out.reshape(B_curr, 16, 16, 1024).permute(0, 3, 1, 2).contiguous()
                real_latents.append(enc_out)
                
            if sum(x.size(0) for x in real_latents) >= NUM_SAMPLES:
                break
                
    real_latents = torch.cat(real_latents, dim=0)[:NUM_SAMPLES]
    real_latents_32 = F.normalize(real_latents, dim=1) * RADIUS

    print("==========================================")
    print(f" 3. Sampling {NUM_SAMPLES} generated samples...")
    print("==========================================")
    fake_latents_32 = []
    batch_size_gen = 25
    num_steps = 50
    linear_t = torch.linspace(0, 1, num_steps + 1, device=device)
    shifted_t = get_shifted_time(linear_t, alpha=8.0)
    t_steps = shifted_t.flip(0)
    
    with torch.no_grad():
        for _ in range(math.ceil(NUM_SAMPLES / batch_size_gen)):
            B_curr = min(batch_size_gen, NUM_SAMPLES - len(fake_latents_32) * batch_size_gen)
            if B_curr <= 0: break
                
            z = torch.randn(B_curr, 1024, 16, 16, device=device)
            z = F.normalize(z, dim=1) * RADIUS
            y = torch.full((B_curr,), TARGET_CLASS, device=device, dtype=torch.long)
            
            for i in tqdm(range(num_steps), desc="Sampling"):
                t_curr = t_steps[i]
                t_next = t_steps[i+1]
                t_batch = torch.full((B_curr,), t_curr, device=device)
                
                d_cur = model(z, t_batch, y)
                if isinstance(d_cur, tuple): d_cur = d_cur[0]
                
                unit_z = F.normalize(z, dim=1)
                d_radial = torch.sum(d_cur * unit_z, dim=1, keepdim=True) * unit_z
                d_tangent = d_cur - d_radial
                
                dt = t_next - t_curr
                theta = dt * torch.norm(d_tangent, dim=1, keepdim=True) / RADIUS
                tangent_direction = F.normalize(d_tangent, dim=1)
                
                z = torch.cos(theta) * z + torch.sin(theta) * tangent_direction * RADIUS
                
            z_final = F.normalize(z, dim=1) * RADIUS
            fake_latents_32.append(z_final)
            
    fake_latents_32 = torch.cat(fake_latents_32, dim=0)[:NUM_SAMPLES]

    print("==========================================")
    print(" 4. Per-channel energy (RMS) analysis and plots")
    print("==========================================")
    
    def get_channel_energy(tensor):
        # tensor shape: (B, C, H, W)
        return torch.sqrt(torch.mean(tensor**2, dim=(0, 2, 3)))
        
    real_energy = get_channel_energy(real_latents_32) # (1024,)
    fake_energy = get_channel_energy(fake_latents_32) # (1024,)
    
    real_sorted, _ = torch.sort(real_energy, descending=True)
    fake_sorted, _ = torch.sort(fake_energy, descending=True)
    
    THEORETICAL_UNIFORM = RADIUS / math.sqrt(1024)
    
    print(f"\n[Channel energy statistics: real]")
    print(f" - max channel energy: {real_sorted[0].item():.4f}")
    print(f" - min channel energy: {real_sorted[-1].item():.4f}")
    print(f" - mean energy: {real_energy.mean().item():.4f} (uniform reference: {THEORETICAL_UNIFORM:.1f})")
    print(f" - Top 10 / bottom 10 ratio: {real_sorted[:10].mean() / real_sorted[-10:].mean():.1f}x")

    print(f"\n[Channel energy statistics: generated]")
    print(f" - max channel energy: {fake_sorted[0].item():.4f}")
    print(f" - min channel energy: {fake_sorted[-1].item():.4f}")
    print(f" - mean energy: {fake_energy.mean().item():.4f} (uniform reference: {THEORETICAL_UNIFORM:.1f})")
    print(f" - Top 10 / bottom 10 ratio: {fake_sorted[:10].mean() / fake_sorted[-10:].mean():.1f}x")

    os.makedirs("analysis_results", exist_ok=True)
    plt.figure(figsize=(12, 6))
    
    plt.plot(real_sorted.cpu().numpy(), label='Real Latents (Projected to 32)', color='blue', alpha=0.8)
    plt.plot(fake_sorted.cpu().numpy(), label='Generated Latents (Projected to 32)', color='red', alpha=0.8)
    plt.axhline(y=THEORETICAL_UNIFORM, color='green', linestyle='--', label=f'Ideal Uniform Energy ({THEORETICAL_UNIFORM})')
    
    plt.title('Channel Energy Distribution (Sorted)')
    plt.xlabel('Channel Rank (0 to 1023)')
    plt.ylabel('RMS Energy')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    
    save_path = "analysis_results/channel_imbalance_analysis.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved analysis chart: {save_path}")
    print("   The y axis is logarithmic. A sharply falling tail indicates energy concentrated in few channels.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae_ckpt", type=str, required=True)
    parser.add_argument("--dit_ckpt", type=str, required=True)
    parser.add_argument("--config", type=str, default="config_stage2.yaml")
    parser.add_argument("--model", type=str, default="LightningDiT-XL/1")
    parser.add_argument("--image_size", type=int, default=256)
    args = parser.parse_args()
    main(args)