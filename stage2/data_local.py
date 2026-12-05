"""
Local ImageFolder dataloader for ImageNet-1k.

The original `utils.load_imagenet_dataloader` pulls `ILSVRC/imagenet-1k` from the
HuggingFace Hub, which is a *gated* dataset and cannot be loaded offline. This module
provides a drop-in loader backed by a local ImageFolder layout
(`<root>/train/<synset>/*.JPEG`) that yields the same batch dict format
({'image': Tensor[B,3,H,W], 'label': Tensor[B]}) and the exact ADM/DiT-training
preprocessing used by the project.

Label semantics: ImageFolder assigns class indices by sorted synset name, which is
the standard ImageNet class ordering. This is irrelevant to gFID (a distribution
metric) and matches the conditioning convention used elsewhere in the repo.
"""
import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder

DEFAULT_ROOT = "/path/to/data/imagenet"


def center_crop_arr(pil_image, image_size):
    """ADM center crop (identical to utils.center_crop_arr / train_dit_riemann.center_crop_arr)."""
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


class DictImageFolder(Dataset):
    """ImageFolder that returns {'image', 'label'} (matches the HF batch format)."""
    def __init__(self, root, transform):
        self.samples = ImageFolder(root).samples  # list[(path, class_idx)]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        return {"image": self.transform(img), "label": label}


def build_dit_train_transform(image_size=256):
    return transforms.Compose([
        transforms.Lambda(lambda im: center_crop_arr(im, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def load_imagenet_local(root=DEFAULT_ROOT, batch_size=256, image_size=256,
                        num_workers=8, drop_last=True):
    """Returns (train_loader, None). train_loader yields {'image','label'} dict batches."""
    train_root = os.path.join(root, "train")
    train_ds = DictImageFolder(train_root, build_dit_train_transform(image_size))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
    )
    return train_loader, None
