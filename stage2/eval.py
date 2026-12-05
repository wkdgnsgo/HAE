import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import torch.nn.functional as F

from tqdm import tqdm
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import shutil

import sys
import subprocess

from omegaconf import OmegaConf
from torchvision import transforms
from torchvision.utils import save_image

# --- Custom Modules ---
from model import DinoAutoencoderV3_EarlyFusion
from utils import load_imagenet_dataloader, ssim
from pytorch_fid.fid_score import calculate_fid_given_paths


def worker(rank, world_size, args, config):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '8888'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    tmp_recon = os.path.join(args.output_dir, "tmp_recon")
    tmp_orig = os.path.join(args.output_dir, "tmp_orig")
    need_npz_generation = not os.path.exists(args.ref_npz)

    if rank == 0:
        os.makedirs(tmp_recon, exist_ok=True)
        if need_npz_generation:
            os.makedirs(tmp_orig, exist_ok=True)
            print(f"[{args.ref_npz}] not found. Computing reference statistics first...")
    
    dist.barrier()

    model = DinoAutoencoderV3_EarlyFusion(
        decoder_cfg=config.decoder,
        dino_cfg=config.dino,
    )
    
    ckpt_path = "/path/to/data_root/dinov3_autoencoder/ema_model_step_350000.pt"
    ckpt = torch.load(ckpt_path, map_location='cpu')

    if "state_dict" in ckpt:
        model_state_dict = ckpt["state_dict"]
    elif "model" in ckpt:
        model_state_dict = ckpt["model"]
    else:
        model_state_dict = ckpt

    model.load_state_dict(model_state_dict, strict=True)
    model.cuda(rank)
    model = DDP(model, device_ids=[rank])
    model.eval()

    _, base_val_loader = load_imagenet_dataloader(
        dataset_name=config.dataset.name,
        batch_size=32,
        num_workers=config.training.num_workers
    )
    val_dataset = base_val_loader.dataset
    
    sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=32, sampler=sampler, 
        num_workers=0, drop_last=False, pin_memory=True
    )

    imagenet_norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    
    psnr_list = []
    
    pbar = tqdm(val_loader, disable=(rank != 0), desc="Evaluating")

    with torch.no_grad():
        for step, batch in enumerate(pbar):
            images = batch['image'].cuda(rank)
            images_imagenet_norm = imagenet_norm(images)
            reconstructed_images, _ = model(images_imagenet_norm)

            recon_clamped = reconstructed_images.clamp(0, 1)
            mse = F.mse_loss(recon_clamped, images, reduction='none').view(images.size(0), -1).mean(dim=1)
            mse = torch.max(mse, torch.tensor(1e-10).cuda(rank))
            psnr_batch = 10 * torch.log10(1.0 / mse)
            
            psnr_list.extend(psnr_batch.tolist())

            for i in range(images.size(0)):
                file_name = f"rank{rank}_step{step}_idx{i}.png"
                save_image(recon_clamped[i], os.path.join(tmp_recon, file_name))
                
                if need_npz_generation:
                    save_image(images[i], os.path.join(tmp_orig, file_name))

    gathered_psnr = [None for _ in range(world_size)]
    dist.all_gather_object(gathered_psnr, psnr_list)

    if rank == 0:
        all_psnr = []
        for p_list in gathered_psnr:
            all_psnr.extend(p_list)
        
        all_psnr = all_psnr[:len(val_dataset)]
        
        abs_npz_path = os.path.abspath(args.ref_npz)
        
        if need_npz_generation:
            print(f"Reference images saved. Computing FID statistics into {abs_npz_path}...")
            
            try:
                subprocess.run([
                    sys.executable, "-m", "pytorch_fid", 
                    "--save-stats", tmp_orig, abs_npz_path,
                    "--device", "cuda:0"
                ], check=True)
                print(f"Reference statistics written: {abs_npz_path}")
            except subprocess.CalledProcessError as e:
                print("\n[Error] pytorch_fid failed and no file was written.")
                print("Possible causes: out of GPU memory or an environment problem.")
                raise e

        print("\nCalculating FID Score...")
        fid_score = calculate_fid_given_paths(
            paths=[abs_npz_path, tmp_recon],
            batch_size=128,
            device=torch.device('cuda:0'),
            dims=2048
        )
        
        avg_psnr = np.mean(all_psnr)
        print("="*40)
        print(f"Final FID  : {fid_score:.4f}")
        print(f"Final PSNR : {avg_psnr:.4f}")
        print("="*40)

        plt.figure(figsize=(10, 6))
        plt.hist(all_psnr, bins=30, color='skyblue', edgecolor='black')
        plt.title('PSNR Distribution on Validation Set')
        plt.xlabel('PSNR')
        plt.ylabel('Frequency')
        plt.grid(axis='y', alpha=0.75)
        plt.savefig(os.path.join(args.output_dir, "psnr_histogram.png"))
        print(f"Saved histogram: {os.path.join(args.output_dir, 'psnr_histogram.png')}")

        print("Cleaning up temporary folders...")
        shutil.rmtree(tmp_recon)
        if need_npz_generation and os.path.exists(tmp_orig):
            shutil.rmtree(tmp_orig)
        print("Evaluation finished.")

    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description='Distributed Autoencoder Evaluation')
    parser.add_argument('--config', type=str, default='config_stage2.yaml', help='Path to the config file.')
    parser.add_argument('--ref_npz', type=str, default='/path/to/data_root/dinov3_autoencoder/val256.npz', help='Path to the reference npz file for FID.')
    parser.add_argument('--output_dir', type=str, default='./eval_outputs', help='Directory to save outputs')
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    os.makedirs(args.output_dir, exist_ok=True)

    world_size = torch.cuda.device_count()
    if world_size < 1:
        raise RuntimeError("No GPU available.")
    
    print(f"Starting distributed evaluation on {world_size} GPUs.")
    
    mp.spawn(worker, nprocs=world_size, args=(world_size, args, config))


if __name__ == "__main__":
    main()