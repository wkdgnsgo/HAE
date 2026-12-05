"""Protocol check for rFID:
1) dump ImageNet-val originals center-cropped at 256/512 (same preprocessing as recon_fid.py)
2) paper-protocol rFID = FID(reconstructions, val originals)  [what AE papers report]
3) offset proof = FID(val originals, ADM VIRTUAL reference)   [nonzero even for a perfect AE]
Reuses the 50k recon dirs already saved by recon_fid.py."""
import os, argparse
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from data_local import center_crop_arr
from pytorch_fid.fid_score import calculate_fid_given_paths

VAL = "/path/to/data/imagenet/val"

class CropDataset(Dataset):
    def __init__(self, samples, size):
        self.samples = samples; self.size = size
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        pil = center_crop_arr(Image.open(self.samples[i][0]).convert("RGB"), self.size)
        return transforms.functional.pil_to_tensor(pil), i

def dump(size, out_dir, workers=16):
    os.makedirs(out_dir, exist_ok=True)
    samples = ImageFolder(VAL).samples
    if len(os.listdir(out_dir)) >= len(samples):
        print(f"[dump {size}] already complete"); return
    dl = DataLoader(CropDataset(samples, size), batch_size=64, num_workers=workers, shuffle=False)
    n = 0
    for imgs, idx in dl:
        for j in range(imgs.shape[0]):
            Image.fromarray(imgs[j].permute(1, 2, 0).numpy()).save(os.path.join(out_dir, f"o{idx[j].item():06d}.png"))
        n += imgs.shape[0]
        if n % 6400 == 0: print(f"[dump {size}] {n}/{len(samples)}", flush=True)
    print(f"[dump {size}] done: {n}")

def fid(a, b, label):
    v = calculate_fid_given_paths([a, b], batch_size=64, device="cuda", dims=2048)
    print(f"FID[{label}]: {v:.4f}", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scratch", required=True)
    a = p.parse_args()
    s = a.scratch
    dump(256, f"{s}/val_orig256"); dump(512, f"{s}/val_orig512")
    fid(f"{s}/rfid256_50k", f"{s}/val_orig256", "paper-protocol rFID@256 (recon vs val-orig)")
    fid(f"{s}/rfid512_50k", f"{s}/val_orig512", "paper-protocol rFID@512 (recon vs val-orig)")
    fid("VIRTUAL_imagenet256_labeled.npz", f"{s}/val_orig256", "offset: val-orig-256 vs ADM ref")
    fid("VIRTUAL_imagenet512.npz", f"{s}/val_orig512", "offset: val-orig-512 vs ADM ref")
    print("PROTOCOL_CHECK_DONE")
