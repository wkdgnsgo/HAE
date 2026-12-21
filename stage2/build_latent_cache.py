"""
Precompute HAE (DINOv3) latents for the ImageNet train set so Stage-2 training
doesn't re-encode every image every epoch.

Stores, per GPU shard, an fp16 memmap of shape (N_r, 2, 1024, 16, 16):
  dim1 = [original, horizontally-flipped]  (to preserve RandomHorizontalFlip aug)
plus int16 labels. fp16 is ample for these bounded latents (|v| << 65504) and has
finer mantissa than bf16. Latents are stored RAW (native radius); training applies
F.normalize(.,dim=1)*32 exactly as in the on-the-fly path.

~1.28M imgs x 2 flips x 1024x16x16 x 2 bytes ≈ 1.34 TB total.
Run: accelerate not needed; uses torch.multiprocessing over 4 GPUs.
"""
import os, json, argparse
os.environ.setdefault("TRITON_CACHE_DIR", "/path/to/workspace/.triton_cache")

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
from PIL import Image
from omegaconf import OmegaConf
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import Dataset, DataLoader

TRAIN_ROOT = "/path/to/data/imagenet/train"
VAE_CKPT = "/path/to/data_root/dinov3_autoencoder/ema_model_step_43000.pt"
NORM = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))


def center_crop_arr(pil, s):
    while min(*pil.size) >= 2 * s:
        pil = pil.resize(tuple(x // 2 for x in pil.size), Image.BOX)
    sc = s / min(*pil.size)
    pil = pil.resize(tuple(round(x * sc) for x in pil.size), Image.BICUBIC)
    a = np.array(pil); y = (a.shape[0]-s)//2; x = (a.shape[1]-s)//2
    return Image.fromarray(a[y:y+s, x:x+s])


class EncodeDataset(Dataset):
    """Returns (orig_normalized, hflip_normalized, label) for a contiguous block."""
    def __init__(self, samples, image_size=256):
        self.samples = samples
        self.size = image_size
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, label = self.samples[i]
        pil = center_crop_arr(Image.open(path).convert("RGB"), self.size)
        t = NORM(transforms.functional.to_tensor(pil))
        tf = NORM(transforms.functional.to_tensor(transforms.functional.hflip(pil)))
        return t, tf, label


def worker(rank, world, samples, cache_dir, image_size, batch_size, num_workers, vae_ckpt, config_path):
    torch.cuda.set_device(rank)
    dev = f"cuda:{rank}"
    N = len(samples)
    lo = (N * rank) // world
    hi = (N * (rank + 1)) // world
    block = samples[lo:hi]
    nb = len(block)
    lat_path = os.path.join(cache_dir, f"shard{rank}_latents.npy")
    lab_path = os.path.join(cache_dir, f"shard{rank}_labels.npy")
    done = os.path.join(cache_dir, f"shard{rank}.done")
    if os.path.exists(done):
        print(f"[rank {rank}] already done ({nb} imgs), skipping"); return

    from model import DinoAutoencoderV3_EarlyFusion
    cfg = OmegaConf.load(config_path)
    vae = DinoAutoencoderV3_EarlyFusion(decoder_cfg=cfg.decoder, dino_cfg=cfg.dino)
    vae.load_state_dict(torch.load(vae_ckpt, map_location="cpu", weights_only=False), strict=True)
    vae.to(dev).eval()

    lat_mm = np.lib.format.open_memmap(lat_path, mode="w+", dtype=np.float16,
                                       shape=(nb, 2, 1024, 16, 16))
    lab_mm = np.lib.format.open_memmap(lab_path, mode="w+", dtype=np.int16, shape=(nb,))

    dl = DataLoader(EncodeDataset(block, image_size), batch_size=batch_size,
                    shuffle=False, num_workers=num_workers, pin_memory=True,
                    persistent_workers=True, prefetch_factor=6, drop_last=False)
    w = 0
    import time; t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for bi, (t, tf, lab) in enumerate(dl):
            b = t.shape[0]
            # fuse original + flip into ONE forward pass (2b,3,H,W) to maximize GPU util
            big = torch.cat([t, tf], 0).to(dev, non_blocking=True)
            z = vae.encode(big)["patch_tokens"]                      # (2b,256,1024)
            z = z.reshape(2 * b, 16, 16, 1024).permute(0, 3, 1, 2)    # (2b,1024,16,16)
            z = z.half().cpu().numpy()
            lat_mm[w:w+b, 0] = z[:b]
            lat_mm[w:w+b, 1] = z[b:]
            lab_mm[w:w+b] = lab.numpy().astype(np.int16)
            w += b
            if rank == 0 and bi % 20 == 0:
                done_frac = w / nb
                rate = w / max(time.time()-t0, 1e-6)
                eta = (nb - w) / max(rate, 1e-6)
                print(f"[rank0] {w}/{nb} ({100*done_frac:.1f}%)  {rate:.0f} img/s/gpu  "
                      f"ETA {eta/60:.1f} min", flush=True)
    lat_mm.flush(); lab_mm.flush()
    open(done, "w").write(str(nb))
    print(f"[rank {rank}] DONE {nb} imgs -> {lat_path}")


def main(args):
    samples = ImageFolder(args.train_root).samples  # deterministic sorted order
    if args.limit > 0:
        samples = samples[:args.limit]
    os.makedirs(args.cache_dir, exist_ok=True)
    N = len(samples)
    counts = [((N*(r+1))//args.world) - ((N*r)//args.world) for r in range(args.world)]
    json.dump({"total": N, "world": args.world, "shard_counts": counts,
               "image_size": args.image_size, "dtype": "float16",
               "shape_per_item": [2, 1024, 16, 16], "flip": True},
              open(os.path.join(args.cache_dir, "manifest.json"), "w"), indent=2)
    print(f"Caching {N} train images x2 flips on {args.world} GPUs -> {args.cache_dir}")
    mp.spawn(worker, args=(args.world, samples, args.cache_dir, args.image_size,
                           args.batch_size, args.num_workers, args.vae_ckpt, args.config),
             nprocs=args.world, join=True)
    print("ALL SHARDS DONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", type=str, default="/path/to/data_root/dinov3_autoencoder/latent_cache_train")
    p.add_argument("--train-root", type=str, default=TRAIN_ROOT, help="ImageNet train folder (<imagenet>/train)")
    p.add_argument("--vae-ckpt", type=str, default=VAE_CKPT, help="path to Stage 1 HAE checkpoint")
    p.add_argument("--config", type=str, default="config_stage2.yaml")
    p.add_argument("--world", type=int, default=4)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=512, help="loader batch; forward pass is 2x this (orig+flip fused)")
    p.add_argument("--num-workers", type=int, default=16, help="dataloader workers per GPU")
    p.add_argument("--limit", type=int, default=0, help="cap #images (smoke test); 0 = all")
    main(p.parse_args())
