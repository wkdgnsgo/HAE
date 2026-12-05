import os
import torch
from torchvision import transforms
from torchvision.utils import save_image
from omegaconf import OmegaConf
from tqdm import tqdm

# --- Custom Modules ---
from model import DinoAutoencoderV3_EarlyFusion 
from utils import load_imagenet_dataloader

def reconstruct_val_images(
    config_path="config_stage2.yaml",
    ckpt_path="/path/to/data_root/dinov3_autoencoder/ema_model_step_43000.pt",
    output_dir="val_reconstructions",
    start_idx=100,
    end_idx=200
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    config = OmegaConf.load(config_path)
    
    print(f"Loading model from {ckpt_path}...")
    model = DinoAutoencoderV3_EarlyFusion(
        decoder_cfg=config.decoder,
        dino_cfg=config.dino,
        train_cnn_embedder=False
    )
    
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt, strict=True)
    model.to(device)
    model.eval()

    _, val_loader = load_imagenet_dataloader(
        dataset_name=config.dataset.name,
        batch_size=16,
        num_workers=config.training.num_workers
    )
    
    imagenet_norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    
    img_count = 0
    print(f"Starting reconstruction from index {start_idx} to {end_idx - 1}...")

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Processing Validation Images"):
            images = batch['image'].to(device)
            
            for i in range(images.size(0)):
                if start_idx <= img_count < end_idx:
                    single_image = images[i:i+1] 
                    
                    inp_imgs = imagenet_norm(single_image)
                    
                    recon_clean, _ = model(inp_imgs)
                    recon_clean = recon_clean.clamp(0, 1)
                    
                    comparison = torch.cat([single_image.clamp(0, 1), recon_clean], dim=3)
                    
                    save_path = os.path.join(output_dir, f"recon_{img_count:04d}.png")
                    save_image(comparison, save_path)
                    
                img_count += 1
                
                if img_count >= end_idx:
                    break
            
            if img_count >= end_idx:
                break
                
    print(f"Done! Reconstructed images are saved in '{output_dir}'.")

if __name__ == "__main__":
    reconstruct_val_images(
        start_idx=100, 
        end_idx=200
    )