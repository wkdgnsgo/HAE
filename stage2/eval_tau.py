import os
import torch
import torch.multiprocessing as mp
import numpy as np
import tempfile
import argparse
from tqdm import tqdm
from omegaconf import OmegaConf

from pytorch_fid.inception import InceptionV3
from utils import load_imagenet_dataloader

torch.set_float32_matmul_precision('high')

def worker(rank, world_size, args, tmpdir_path):
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"

    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
    model = InceptionV3([block_idx]).to(device)
    model.eval()

    config = OmegaConf.load(args.config)
    _, base_val_loader = load_imagenet_dataloader(
        dataset_name=config.dataset.name,
        batch_size=args.batch_size,
        num_workers=config.training.num_workers
    )
    dataset = base_val_loader.dataset
    total_samples = len(dataset)

    samples_per_gpu = total_samples // world_size
    rem = total_samples % world_size
    
    local_num_samples = samples_per_gpu + (1 if rank < rem else 0)
    global_start_idx = samples_per_gpu * rank + min(rank, rem)

    indices = list(range(global_start_idx, global_start_idx + local_num_samples))
    subset = torch.utils.data.Subset(dataset, indices)
    
    local_loader = torch.utils.data.DataLoader(
        subset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True
    )

    if rank == 0:
        pbar = tqdm(local_loader, desc=f"Extracting Features (8 GPUs)")
    else:
        pbar = local_loader

    features = []
    with torch.no_grad():
        for batch in pbar:
            images = batch['image'].to(device) 
            
            pred = model(images)[0]
            pred = pred.squeeze(-1).squeeze(-1)
            
            features.append(pred.cpu().numpy())

    features = np.concatenate(features, axis=0)
    
    np.save(os.path.join(tmpdir_path, f"feat_{rank}.npy"), features)


def main():
    parser = argparse.ArgumentParser(description='8 GPU Inception Feature Extractor')
    parser.add_argument('--config', type=str, default='config_stage2.yaml', help='Path to the config file.')
    parser.add_argument('--out_npz', type=str, default='/path/to/data_root/dinov3_autoencoder/val256.npz', help='output NPZ path')
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    world_size = 8
    if torch.cuda.device_count() < world_size:
        raise RuntimeError(f"Found {torch.cuda.device_count()} GPUs; 8 are required.")

    print("="*50)
    print(f"Computing reference image statistics (NPZ) on 8 GPUs.")
    print(f"Output: {args.out_npz}")
    print("="*50)

    with tempfile.TemporaryDirectory() as tmpdirname:
        mp.spawn(worker, args=(world_size, args, tmpdirname), nprocs=world_size, join=True)

        print("\nFeature extraction finished on all GPUs. Computing mean (mu) and covariance (sigma)...")

        all_features = []
        for i in range(world_size):
            feat = np.load(os.path.join(tmpdirname, f"feat_{i}.npy"))
            all_features.append(feat)
        
        all_features = np.concatenate(all_features, axis=0)
        print(f"Collected features for {all_features.shape[0]} images (dim {all_features.shape[1]}).")

        mu = np.mean(all_features, axis=0)
        sigma = np.cov(all_features, rowvar=False)

        np.savez(args.out_npz, mu=mu, sigma=sigma)
        
        print(f"NPZ file written: {args.out_npz}")

if __name__ == "__main__":
    main()