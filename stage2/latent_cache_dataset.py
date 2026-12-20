"""
Dataset over precomputed HAE latents (see build_latent_cache.py).

Yields {'latent': FloatTensor(1024,16,16), 'label': int}. Latents are stored RAW
(native radius); the training loop applies F.normalize(.,dim=1)*32 just like the
on-the-fly path. RandomHorizontalFlip is reproduced by randomly choosing the stored
original (flip idx 0) or pre-flipped (idx 1) latent.
"""
import os, json, random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class LatentCacheDataset(Dataset):
    def __init__(self, cache_dir, use_flip=True):
        self.cache_dir = cache_dir
        self.use_flip = use_flip
        man = json.load(open(os.path.join(cache_dir, "manifest.json")))
        self.world = man["world"]
        # memmap each shard lazily (open in workers); store paths + sizes now
        self.lat_paths, self.lab_paths, self.counts = [], [], []
        for r in range(self.world):
            assert os.path.exists(os.path.join(cache_dir, f"shard{r}.done")), f"shard{r} not finished"
            self.lat_paths.append(os.path.join(cache_dir, f"shard{r}_latents.npy"))
            self.lab_paths.append(os.path.join(cache_dir, f"shard{r}_labels.npy"))
            self.counts.append(int(man["shard_counts"][r]))
        self.offsets = np.cumsum([0] + self.counts)
        self.total = int(self.offsets[-1])
        self._lat = [None] * self.world   # opened per-worker
        self._lab = [None] * self.world

    def __len__(self):
        return self.total

    def _shard(self, i):
        s = int(np.searchsorted(self.offsets, i, side="right") - 1)
        return s, i - int(self.offsets[s])

    def __getitem__(self, i):
        s, j = self._shard(i)
        if self._lat[s] is None:  # mmap_mode='r' -> lazy, per-process page cache
            self._lat[s] = np.load(self.lat_paths[s], mmap_mode="r")
            self._lab[s] = np.load(self.lab_paths[s], mmap_mode="r")
        f = random.randint(0, 1) if self.use_flip else 0
        lat = np.asarray(self._lat[s][j, f], dtype=np.float32)   # (1024,16,16)
        label = int(self._lab[s][j])
        return {"latent": torch.from_numpy(lat), "label": label}


def load_latent_cache(cache_dir, batch_size, num_workers=8, use_flip=True):
    ds = LatentCacheDataset(cache_dir, use_flip=use_flip)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                    pin_memory=True, drop_last=True, persistent_workers=(num_workers > 0),
                    prefetch_factor=4 if num_workers > 0 else None)
    return dl, ds
