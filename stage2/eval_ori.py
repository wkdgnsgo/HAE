import torch
from tqdm import tqdm
import wandb
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
from accelerate import Accelerator
from omegaconf import OmegaConf
import argparse
import lpips
import torch.nn.functional as F
from torchvision.utils import make_grid
from torchvision import transforms
from model import DinoAutoencoderV3_EarlyFusion
from utils import load_imagenet_dataloader, create_optimizer, save_images, psnr, ssim
from safetensors.torch import load_file as load_safetensors
from pytorch_fid.fid_score import calculate_fid_given_paths
import tempfile
import numpy as np
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser(description='Train dino autoencoder without quantization.')
    parser.add_argument('--config', type=str, default='config_stage2.yaml', help='Path to the config file.')
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    
    # --- Autoencoder Model ---
    model = DinoAutoencoderV3_EarlyFusion(
        decoder_cfg=config.decoder,
        dino_cfg=config.dino,
    )


    ckpt = torch.load("/path/to/data_root/dinov3_autoencoder/output_gan_tau55/ema_model_step_8800.pt", map_location='cpu')

    if "state_dict" in ckpt:
        model_state_dict = ckpt["state_dict"]
    elif "model" in ckpt:
        model_state_dict = ckpt["model"]
    else:
        model_state_dict = ckpt
    #188000 0.7 
    #269000 0.5
    #273000 0.7  
    #345000 0.37
    #350000 0.37
    #365000 0.39
    #375000 0.39
    #385000 0.4
    #400000 0.4
    #408000 0.4

    model.load_state_dict(model_state_dict, strict=True)

    model.cuda()

    # --- Dataloaders ---
    _, val_loader = load_imagenet_dataloader(
        dataset_name=config.dataset.name,
        batch_size=128,
        num_workers=config.training.num_workers
    )
    imagenet_norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    samples = []
    recon_samples = []
    latent_samples = []
    model.eval()
    pbar = tqdm(val_loader)
    with torch.no_grad():
        for step, batch in enumerate(pbar):
            images = batch['image'].cuda()
            images_imagenet_norm = imagenet_norm(images)
            reconstructed_images, _ = model(images_imagenet_norm)


            samples.append(images.cpu())
            recon_samples.append(reconstructed_images.cpu())

        samples = torch.cat(samples, dim=0)
        recon_samples = torch.cat(recon_samples, dim=0)
    
    psnr_values = psnr(recon_samples, samples)
    with tempfile.TemporaryDirectory() as tmpdir1:
        with tempfile.TemporaryDirectory() as tmpdir2:
            save_images(samples, tmpdir1, start_idx=0)
            save_images(recon_samples, tmpdir2, start_idx=0)
            fid_score = calculate_fid_given_paths(
                paths=[tmpdir1, tmpdir2],
                batch_size=128,
                device='cuda',
                dims=2048
            )
    
    print("FID: ", fid_score)
    print("PSNR: ", np.mean(psnr_values))
    
    plt.hist(np.array(psnr_values), bins=30)
    plt.savefig("psnr_histogram.png")


if __name__ == "__main__":
    main()