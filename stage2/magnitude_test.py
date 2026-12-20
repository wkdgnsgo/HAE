import torch
import torch.nn.functional as F
import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms
from omegaconf import OmegaConf
from tqdm import tqdm

from model import DinoAutoencoderV3_EarlyFusion
from utils import load_imagenet_dataloader

os.environ["CUDA_VISIBLE_DEVICES"] = "7"

def denormalize(tensor):
    """Undo normalization to the [0, 1] range for visualization (returns a CPU numpy array)"""
    img = torch.clamp(tensor, 0.0, 1.0)
    return img.cpu().permute(1, 2, 0).numpy()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config_stage2.yaml')
    parser.add_argument('--ae_ckpt', type=str, default="/path/to/data_root/dinov3_autoencoder/ema_model_step_43000.pt")
    parser.add_argument('--dataset_name', type=str, default='ILSVRC/imagenet-1k')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--output_dir', type=str, default='./recon_results_golden_retriever', help='Directory to save results')
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    
    # ---------------------------------------------------------
    # 1. Load Config & Model
    # ---------------------------------------------------------
    config = OmegaConf.load(args.config)
    model = DinoAutoencoderV3_EarlyFusion(
        dino_cfg=config.dino, 
        decoder_cfg=config.decoder, 
        train_cnn_embedder=False
    )
    
    ckpt = torch.load(args.ae_ckpt, map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt.get('model', ckpt))
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    # ---------------------------------------------------------
    # 2. Load Validation Sample
    # ---------------------------------------------------------
    _, val_loader = load_imagenet_dataloader(args.dataset_name, batch_size=args.batch_size)
    imagenet_norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    target_class_idx = 207
    found_img = None
    for batch in tqdm(val_loader):
        imgs, labels = (batch['image'], batch['label']) if isinstance(batch, dict) else batch
        if target_class_idx in labels:
            idx = (labels == target_class_idx).nonzero(as_tuple=True)[0][0]
            found_img = imgs[idx].unsqueeze(0).to(device)
            break
    if found_img is None: found_img = imgs[0].unsqueeze(0).to(device)

    # ---------------------------------------------------------
    # 3. Latent Manipulation
    # ---------------------------------------------------------
    img_input = imagenet_norm(found_img)
    with torch.no_grad():
        z = model.encode(img_input)
        patch_tokens = z['patch_tokens']
        B, N, C = patch_tokens.shape
        H = W = int(N**0.5)
        feat = patch_tokens.permute(0, 2, 1).contiguous().reshape(B, C, H, W)
        
        z_mag = torch.norm(feat, p=2, dim=1, keepdim=True)
        z_norm = feat / (z_mag + 1e-8)
        avg_orig_scale = z_mag.mean().item()

        images_list = [found_img] # 1. GT
        labels_list = ["(GT)"]
        
        # 2. Original Recon
        recon_orig = model.decoder(feat).clamp(0, 1)
        images_list.append(recon_orig)
        labels_list.append(f"(s={avg_orig_scale:.1f}, g=0)")

        # 3-6. Fixed Scales (8, 10, 16, 20)
        target_scales = [8, 10, 16, 20]
        for s in target_scales:
            recon_s = model.decoder(z_norm * s).clamp(0, 1)
            images_list.append(recon_s)
            labels_list.append(f"(s={s}, g=0)")

        g_val = 0.1
        noise = torch.randn_like(z_norm) * g_val
        z_noisy_norm = F.normalize(z_norm + noise, p=2, dim=1)
        recon_noisy = model.decoder(z_noisy_norm * z_mag).clamp(0, 1)
        images_list.append(recon_noisy)
        labels_list.append(f"(s={avg_orig_scale:.1f}, g={g_val})")

    # ---------------------------------------------------------
    # 4. Visualization (1x7 Grid)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 7, figsize=(25, 5))
    
    labels_list = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)"]
    for i, ax in enumerate(axes):
        img_vis = denormalize(images_list[i][0])
        ax.imshow(img_vis)
        
        ax.set_xlabel(labels_list[i], fontsize=18, fontweight='bold', labelpad=10)
        
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    plt.tight_layout()
    save_path = os.path.join(args.output_dir, "golden_retriever_1x7_tagged.png")
    plt.savefig(save_path, bbox_inches='tight')
    print(f">> Saved results with tags: {save_path}")

if __name__ == "__main__":
    main()