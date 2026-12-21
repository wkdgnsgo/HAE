"""Image saving and ADM center-crop preprocessing utilities for Stage 2 evaluation."""
import os
import numpy as np
import torch
from PIL import Image


def tensor2img(x: torch.Tensor) -> np.ndarray:
    x = (x * 255).clip(0, 255).to(torch.uint8)
    if x.shape[1] == 3:
        return x.permute(0, 2, 3, 1).detach().cpu().numpy()
    return x[:, 0][..., None].repeat([1, 1, 1, 3]).detach().cpu().numpy()


def save_images(x: torch.Tensor, save_dir: str, start_idx: int = 0) -> None:
    arr = tensor2img(x)
    for i in range(arr.shape[0]):
        img = Image.fromarray(arr[i], "RGB")
        img.save(os.path.join(save_dir, f"{i + start_idx}.png"))


def center_crop_arr(pil_image: Image.Image, image_size: int) -> Image.Image:
    """ADM center-crop preprocessing (https://github.com/openai/guided-diffusion)."""
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y : crop_y + image_size, crop_x : crop_x + image_size])
