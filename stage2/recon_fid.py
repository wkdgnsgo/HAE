"""rFID diagnostic: encode->decode ImageNet-val at a given resolution with the DiT-pipeline AE
(ema_model_step_43000.pt), save reconstructions, and compute FID vs reference stats.
This measures the AE's gFID *ceiling* at that resolution (clean-latent version).
Runs on a single GPU so it can share the box with training."""
import os, sys, types, importlib.machinery, argparse
os.environ.setdefault("TRITON_CACHE_DIR", "/path/to/workspace/.triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/path/to/workspace/.torchinductor_cache")
for _m in ("onnx", "onnxsim"):
    try: __import__(_m)
    except Exception:
        s = types.ModuleType(_m); s.__spec__ = importlib.machinery.ModuleSpec(_m, loader=None); s.__path__ = []
        if _m == "onnxsim": s.simplify = lambda *a, **k: (None, False)
        sys.modules[_m] = s
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.datasets import ImageFolder
from omegaconf import OmegaConf
from model import DinoAutoencoderV3_EarlyFusion
from data_local import center_crop_arr
from pytorch_fid.fid_score import calculate_fid_given_paths

VAE_CKPT = "/path/to/data_root/dinov3_autoencoder/ema_model_step_43000.pt"
VAL = "/path/to/data/imagenet/val"
NORM = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

def main(a):
    dev = "cuda:0"
    cfg = OmegaConf.load("config_stage2.yaml")
    vae = DinoAutoencoderV3_EarlyFusion(decoder_cfg=cfg.decoder, dino_cfg=cfg.dino)
    vae.load_state_dict(torch.load(VAE_CKPT, map_location="cpu", weights_only=False), strict=True)
    vae.to(dev).eval()

    samples = ImageFolder(VAL).samples
    stride = max(1, len(samples) // a.n)
    idxs = list(range(0, len(samples), stride))[:a.n]   # class-balanced spread (val is class-sorted)
    os.makedirs(a.out_dir, exist_ok=True)
    to01 = lambda pil: transforms.functional.to_tensor(center_crop_arr(pil, a.image_size))

    done = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for bstart in range(0, len(idxs), a.batch):
            b = idxs[bstart:bstart + a.batch]
            imgs01 = torch.stack([to01(Image.open(samples[i][0]).convert("RGB")) for i in b]).to(dev)
            recon, _ = vae(NORM(imgs01))
            recon = recon.float().clamp(0, 1).cpu()
            for j in range(recon.shape[0]):
                arr = (recon[j].permute(1, 2, 0).numpy() * 255).round().astype("uint8")
                Image.fromarray(arr).save(os.path.join(a.out_dir, f"r{bstart + j:06d}.png"))
            done += len(b)
            if (bstart // a.batch) % 20 == 0:
                print(f"{done}/{len(idxs)} reconstructed", flush=True)

    print(f"Computing rFID vs {a.ref_npz} ...", flush=True)
    fid = calculate_fid_given_paths([a.ref_npz, a.out_dir], batch_size=64, device=dev, dims=2048)
    print(f"rFID(image_size={a.image_size}, N={len(idxs)}): {fid:.4f}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--ref-npz", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--batch", type=int, default=16)
    main(p.parse_args())
