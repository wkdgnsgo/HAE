"""
RFM (Riemannian Flow Matching) DiT training — QK-Norm enabled variant.

Derived from train_dit_riemann.py with these deliberate changes:
  * use_qknorm=True               (the experiment: enable QK-Norm in attention)
  * local ImageFolder dataloader  (HF imagenet-1k is gated / offline-unavailable)
  * bf16 mixed precision          (config intends bf16; ~2x faster on B200)
  * trained FROM SCRATCH          (qknorm changes architecture -> cannot resume the
                                    non-qknorm 550-epoch checkpoint)
  * no wandb dependency           (periodic local PNG grid + log.txt only)
  * saves both EMA and raw model weights per checkpoint

Everything else (radius=32 sphere, SLERP geodesic target, tangent+radial loss,
optimizer, EMA decay, timestep shift) is identical to train_dit_riemann.py.
"""
import os, sys, types, importlib.machinery
# efficientvit.apps transitively imports onnx/onnxsim (export utils we never call); stub them.
for _m in ("onnx", "onnxsim"):
    try:
        __import__(_m)
    except Exception:
        _stub = types.ModuleType(_m); _stub.__spec__ = importlib.machinery.ModuleSpec(_m, loader=None)
        _stub.__path__ = []
        if _m == "onnxsim":
            _stub.simplify = lambda *a, **k: (None, False)
        sys.modules[_m] = _stub

os.environ.setdefault("TRITON_CACHE_DIR", "/path/to/workspace/.triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/path/to/workspace/.torchinductor_cache")

import argparse, logging, math
from time import time
from glob import glob
from copy import deepcopy
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid, save_image
from omegaconf import OmegaConf
from accelerate import Accelerator

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from lightningdit import LightningDiT_models
from model import DinoAutoencoderV3_EarlyFusion
from data_local import load_imagenet_local

TRAINING_RADIUS = 32.0
VAE_SCALE = 14.0
VAE_CKPT = "/path/to/data_root/dinov3_autoencoder/ema_model_step_43000.pt"


# ----------------------- helpers (verbatim from train_dit_riemann.py) -----------------------
def compute_geodesic_and_velocity(x0, x1, t, radius=32.0):
    x0 = x0.float(); x1 = x1.float(); t = t.float()
    unit_x0 = x0 / radius; unit_x1 = x1 / radius
    t_shape = t.view(-1, 1, 1, 1)
    cos_omega = torch.sum(unit_x0 * unit_x1, dim=1, keepdim=True)
    cos_omega = torch.clamp(cos_omega, -1 + 1e-5, 1 - 1e-5)
    omega = torch.acos(cos_omega)
    sin_omega = torch.sin(omega)
    xt_unit = (torch.sin((1 - t_shape) * omega) / sin_omega) * unit_x0 + \
              (torch.sin(t_shape * omega) / sin_omega) * unit_x1
    ut_unit = (omega / sin_omega) * (torch.cos(t_shape * omega) * unit_x1 -
                                     torch.cos((1 - t_shape) * omega) * unit_x0)
    return xt_unit * radius, ut_unit * radius


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9995):
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag


def mean_flat(x):
    return torch.mean(x, dim=list(range(1, len(x.size()))))


def create_logger(logging_dir, accelerator):
    if accelerator.is_main_process:
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")])
        return logging.getLogger(__name__)
    logger = logging.getLogger(__name__); logger.addHandler(logging.NullHandler()); return logger


def get_shifted_time(t, alpha=8.0):
    return (alpha * t) / (1 + (alpha - 1) * t)


# ----------------------- local validation: sample 8 imgs, save PNG grid -----------------------
@torch.no_grad()
def log_validation(model, vae, accelerator, step, exp_dir, latent_size=16):
    device = accelerator.device
    n, latent = 8, latent_size
    z = torch.randn(n, 1024, latent, latent, device=device)
    z = F.normalize(z, dim=1) * TRAINING_RADIUS
    y = torch.tensor([207, 981, 985, 11, 817, 292, 404, 933], device=device, dtype=torch.long)
    num_steps = 50
    t_steps = get_shifted_time(torch.linspace(0, 1, num_steps + 1, device=device), 8.0).flip(0)
    model.eval()
    for i in range(num_steps):
        t_cur, t_next = t_steps[i], t_steps[i + 1]
        d = model(z, torch.full((n,), t_cur, device=device), y)
        if isinstance(d, tuple): d = d[0]
        unit = F.normalize(z, dim=1)
        d_t = d - torch.sum(d * unit, dim=1, keepdim=True) * unit
        dt = t_next - t_cur
        theta = dt * torch.norm(d_t, dim=1, keepdim=True) / TRAINING_RADIUS
        z = torch.cos(theta) * z + torch.sin(theta) * F.normalize(d_t, dim=1) * TRAINING_RADIUS
    z = F.normalize(z, dim=1) * VAE_SCALE
    vae.decoder.to(device)
    imgs = vae.decode(z).clamp(0, 1)
    os.makedirs(f"{exp_dir}/samples", exist_ok=True)
    save_image(make_grid(imgs, nrow=4, padding=2), f"{exp_dir}/samples/step_{step:07d}.png")


def main(args):
    assert torch.cuda.is_available()
    config = OmegaConf.load(args.config)
    accelerator = Accelerator(gradient_accumulation_steps=args.num_accumulations,
                              mixed_precision="bf16")

    if accelerator.is_main_process:
        os.makedirs(args.results_dir, exist_ok=True)
        idx = len(glob(f"{args.results_dir}/*"))
        name = args.model.replace("/", "-")
        exp_dir = f"{args.results_dir}/{idx:03d}-{name}-riemann-qknorm"
        ckpt_dir = f"{exp_dir}/checkpoints"
        os.makedirs(ckpt_dir, exist_ok=True)
        logger = create_logger(exp_dir, accelerator)
        logger.info(f"Experiment dir: {exp_dir}")
    else:
        logger = create_logger(None, accelerator); exp_dir = ckpt_dir = None

    latent_size = args.image_size // 16
    model = LightningDiT_models[args.model](
        input_size=latent_size, num_classes=1000,
        use_qknorm=True, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024)
    ema = deepcopy(model).to(accelerator.device); requires_grad(ema, False)

    vae = DinoAutoencoderV3_EarlyFusion(decoder_cfg=config.decoder, dino_cfg=config.dino)
    vae.load_state_dict(torch.load(VAE_CKPT, map_location="cpu", weights_only=False), strict=True)
    vae.to(accelerator.device); requires_grad(vae, False); vae.eval()

    logger.info(f"DiT(qknorm) Parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0, betas=(0.9, 0.95), fused=True)

    if args.batch_size % (accelerator.num_processes * args.num_accumulations) != 0:
        raise ValueError("global batch must divide num_processes * num_accumulations")
    per_proc_bs = args.batch_size // (accelerator.num_processes * args.num_accumulations)
    logger.info(f"global batch={args.batch_size}  procs={accelerator.num_processes}  "
                f"accum={args.num_accumulations}  per-proc batch={per_proc_bs}")
    if args.latent_cache:
        from latent_cache_dataset import load_latent_cache
        train_loader, _ = load_latent_cache(args.latent_cache, batch_size=per_proc_bs,
                                            num_workers=args.num_workers)
        logger.info(f"Using precomputed latent cache: {args.latent_cache} (skips encode)")
    else:
        train_loader, _ = load_imagenet_local(batch_size=per_proc_bs, image_size=args.image_size,
                                              num_workers=args.num_workers)
    accelerator.wait_for_everyone()

    model, opt, train_loader = accelerator.prepare(model, opt, train_loader)

    start_epoch = 0
    if args.resume:
        accelerator.load_state(args.resume)                       # model + opt + RNG + sampler
        ema_pt = torch.load(args.resume_ema, map_location="cpu", weights_only=False)
        ema.load_state_dict(ema_pt["ema"])
        start_epoch = args.start_epoch if args.start_epoch is not None else int(ema_pt.get("epoch", 0))
        logger.info(f"Resumed from {args.resume} (ema {args.resume_ema}); start_epoch={start_epoch}")

    model.train(); ema.eval()
    train_steps = 0; running_loss = 0.; running_radial = 0.; log_steps = 0
    start_time = time()
    logger.info(f"Training to epoch {args.epochs} (start={start_epoch}, qknorm=True)...")

    for epoch in range(start_epoch, args.epochs):
        logger.info(f"Beginning epoch {epoch}...")
        for batch in train_loader:
            model.train()
            with accelerator.accumulate(model):
                y = batch['label'].to(accelerator.device)
                with torch.no_grad():
                    if args.latent_cache:
                        x = batch['latent'].to(accelerator.device).float()   # (B,1024,16,16) raw latent
                    else:
                        x = vae.encode(batch['image'].to(accelerator.device))['patch_tokens']
                        x = x.reshape(-1, latent_size, latent_size, 1024).permute(0, 3, 1, 2).contiguous()
                    x = F.normalize(x, dim=1) * TRAINING_RADIUS
                    t = torch.sigmoid(torch.randn((x.shape[0], 1, 1, 1), device=accelerator.device))
                    t = t.clamp(0.0, 0.999)
                    t = 8 * t / (1 + (8 - 1) * t)
                    noises = torch.randn_like(x)
                    noises = F.normalize(noises, dim=1) * TRAINING_RADIUS
                    xt, target_v = compute_geodesic_and_velocity(x, noises, t, radius=TRAINING_RADIUS)

                with accelerator.autocast():
                    model_output = model(xt, t.flatten(), y=y)
                    if isinstance(model_output, tuple):
                        model_output = model_output[0]

                model_output = model_output.float(); xt = xt.float(); target_v = target_v.float()
                unit_xt = F.normalize(xt, dim=1)
                pred_radial = torch.sum(model_output * unit_xt, dim=1, keepdim=True) * unit_xt
                pred_tangent = model_output - pred_radial
                target_radial = torch.sum(target_v * unit_xt, dim=1, keepdim=True) * unit_xt
                target_tangent = target_v - target_radial

                loss_tangent = mean_flat((pred_tangent - target_tangent) ** 2)
                loss_radial = mean_flat((pred_radial) ** 2)
                loss = loss_tangent.mean() + args.lambda_radial * loss_radial.mean()

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    opt.step(); opt.zero_grad()
                    update_ema(ema, accelerator.unwrap_model(model))

                running_loss += loss_tangent.mean().item()
                running_radial += pred_radial.mean().item()

                if accelerator.sync_gradients:
                    log_steps += 1; train_steps += 1
                    if train_steps % args.log_every == 0:
                        torch.cuda.synchronize()
                        if accelerator.is_main_process:
                            sps = log_steps / (time() - start_time)
                            tot = log_steps * accelerator.gradient_accumulation_steps
                            logger.info(f"(step={train_steps:07d}) Loss: {running_loss/tot:.4f}, "
                                        f"Radial: {running_radial/tot:.4f}, Steps/Sec: {sps:.2f}")
                        running_loss = 0.; running_radial = 0.; log_steps = 0; start_time = time()
                    if train_steps % args.val_every == 0 and accelerator.is_main_process:
                        log_validation(ema, vae, accelerator, train_steps, exp_dir, latent_size)
                        start_time = time()

        if accelerator.is_main_process and ((epoch + 1) % args.ckpt_every == 0 or (epoch + 1) == args.epochs):
            accelerator.save_state(f"{ckpt_dir}/accelerator_resume/")
            torch.save({"ema": ema.state_dict(),
                        "model": accelerator.unwrap_model(model).state_dict(),
                        "args": args, "epoch": epoch + 1},
                       f"{ckpt_dir}/{epoch + 1:07d}_ema0995.pt")
            logger.info(f"Saved checkpoint at epoch {epoch + 1}")

    logger.info("Done!")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=str, default="dit_results")
    p.add_argument("--model", type=str, default="LightningDiT-XL/1")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--num-accumulations", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--ckpt-every", type=int, default=5)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--config", type=str, default="config_stage2.yaml")
    p.add_argument("--lambda-radial", type=float, default=0.1, help="weight on radial loss term (0 disables it; radial error still tracked/logged)")
    p.add_argument("--latent-cache", type=str, default=None, help="dir of precomputed HAE latents (skips encode)")
    p.add_argument("--resume", type=str, default=None, help="path to accelerator_resume dir to continue training")
    p.add_argument("--resume-ema", type=str, default=None, help="path to *_ema0995.pt to restore EMA")
    p.add_argument("--start-epoch", type=int, default=None, help="override start epoch (else inferred from ema ckpt)")
    main(p.parse_args())
