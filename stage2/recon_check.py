"""Quick AE reconstruction gate: zero-shot PSNR at a given resolution using the
DiT-pipeline AE (ema_model_step_43000.pt). Single GPU, ~N val images. Saves a grid."""
import os, sys, types, importlib.machinery, argparse
os.environ.setdefault("TRITON_CACHE_DIR", "/path/to/workspace/.triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/path/to/workspace/.torchinductor_cache")
for _m in ("onnx", "onnxsim"):
    try: __import__(_m)
    except Exception:
        s = types.ModuleType(_m); s.__spec__ = importlib.machinery.ModuleSpec(_m, loader=None); s.__path__ = []
        if _m == "onnxsim": s.simplify = lambda *a, **k: (None, False)
        sys.modules[_m] = s
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.utils import make_grid, save_image
from omegaconf import OmegaConf
from model import DinoAutoencoderV3_EarlyFusion
from data_local import center_crop_arr

VAE_CKPT = "/path/to/data_root/dinov3_autoencoder/ema_model_step_43000.pt"
VAL = "/path/to/data/imagenet/val"
NORM = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

def main(a):
    dev = "cuda:0"; torch.cuda.set_device(0)
    cfg = OmegaConf.load("config_stage2.yaml")
    vae = DinoAutoencoderV3_EarlyFusion(decoder_cfg=cfg.decoder, dino_cfg=cfg.dino)
    vae.load_state_dict(torch.load(VAE_CKPT, map_location="cpu", weights_only=False), strict=True)
    vae.to(dev).eval()

    samples = ImageFolder(VAL).samples
    # deterministic spread across classes
    idxs = list(range(0, len(samples), max(1, len(samples) // a.n)))[:a.n]
    to01 = lambda pil: transforms.functional.to_tensor(center_crop_arr(pil, a.image_size))

    psnrs = []; first_in = None; first_out = None
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for bstart in range(0, len(idxs), a.batch):
            b = idxs[bstart:bstart + a.batch]
            imgs01 = torch.stack([to01(Image.open(samples[i][0]).convert("RGB")) for i in b]).to(dev)
            recon, _ = vae(NORM(imgs01))
            recon = recon.float().clamp(0, 1)
            mse = F.mse_loss(recon, imgs01.float(), reduction="none").view(len(b), -1).mean(1)
            mse = torch.clamp(mse, min=1e-10)
            psnrs.extend((10 * torch.log10(1.0 / mse)).tolist())
            if first_in is None:
                first_in = imgs01[:8].cpu(); first_out = recon[:8].cpu()
    psnrs = np.array(psnrs)
    print(f"[image_size={a.image_size}] N={len(psnrs)}  PSNR mean={psnrs.mean():.2f} dB  "
          f"median={np.median(psnrs):.2f}  min={psnrs.min():.2f}  max={psnrs.max():.2f}")
    grid = make_grid(torch.cat([first_in, first_out], 0), nrow=8, padding=2)
    out = f"recon_check_{a.image_size}.png"; save_image(grid, out)
    print(f"saved {out} (top row = input, bottom row = reconstruction)")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--batch", type=int, default=16)
    main(p.parse_args())
