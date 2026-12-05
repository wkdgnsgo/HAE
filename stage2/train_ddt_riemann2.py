# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
A minimal training script for DiT using PyTorch DDP.
"""
import torch
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from accelerate import Accelerator
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms
import numpy as np
from collections import OrderedDict
from PIL import Image
from copy import deepcopy
from omegaconf import OmegaConf
from glob import glob
from time import time
import argparse
import logging
import os
import math
from utils import load_imagenet_dataloader, create_optimizer, save_images, psnr, ssim
from safetensors.torch import load_file as load_safetensors

from DDT import DDT_models
from model import DinoAutoencoderV3_EarlyFusion
from samplers import projected_euler_sampler
import scipy
import torch.nn.functional as F
from PIL import Image
from torchvision.utils import make_grid
import wandb


#################################################################################
#                             Training Helper Functions                         #
#################################################################################

def compute_geodesic_and_velocity(x0, x1, t, radius=32.0):
    """
    x0: target data (normalized to radius 32)
    x1: random noise (normalized to radius 32)
    t: timestep (B, 1, 1, 1)
    """
    unit_x0 = x0 / radius
    unit_x1 = x1 / radius
    
    t_shape = t.view(-1, 1, 1, 1)
    
    cos_omega = torch.sum(unit_x0 * unit_x1, dim=1, keepdim=True)
    cos_omega = torch.clamp(cos_omega, -1 + 1e-5, 1 - 1e-5)
    omega = torch.acos(cos_omega)
    
    sin_omega = torch.sin(omega)
    
    # x_t = ( sin((1-t)W)/sin(W) ) * x0 + ( sin(tW)/sin(W) ) * x1
    xt_unit = (torch.sin((1 - t_shape) * omega) / sin_omega) * unit_x0 + \
              (torch.sin(t_shape * omega) / sin_omega) * unit_x1
              
    # u_t = ( W/sin(W) ) * ( cos(tW)*x1 - cos((1-t)W)*x0 )
    ut_unit = (omega / sin_omega) * (torch.cos(t_shape * omega) * unit_x1 - torch.cos((1 - t_shape) * omega) * unit_x0)
    
    xt = xt_unit * radius
    ut = ut_unit * radius
    
    return xt, ut

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9995):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


def create_logger(logging_dir, accelerator):
    """
    Create a logger that writes to a log file and stdout.
    """
    if accelerator.is_main_process:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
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
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


def mean_flat(x):
    """
    Take the mean over all non-batch dimensions.
    """
    return torch.mean(x, dim=list(range(1, len(x.size()))))

def get_shifted_time(t, alpha=8.0):
    return (alpha * t) / (1 + (alpha - 1) * t)
#################################################################################
#                             Validation (Image Log)                            #
#################################################################################

@torch.no_grad()
def log_validation(model, vae, accelerator, step, stats, args):
    logger = logging.getLogger(__name__)
    model.eval()
    vae.eval()
    
    device = accelerator.device
    num_samples = 8
    image_size = args.image_size // 16 
    in_channels = 1024
    
    TRAIN_SCALE = 32.0 
    VAE_SCALE = 14.0   
    
    # 1. Start from Sphere Noise
    z_init = torch.randn(num_samples, in_channels, image_size, image_size, device=device)
    z_init = F.normalize(z_init, dim=1) * TRAIN_SCALE
    
    fixed_labels = [207, 981, 985, 11, 817, 292, 404, 933]
    y = torch.tensor(fixed_labels, device=device, dtype=torch.long)
    
    num_steps = 50
    linear_t = torch.linspace(0, 1, num_steps + 1, device=device)
    
    wandb_images = []
    
    for shift_val in [8.0, 1.0]:
        z = z_init.clone() 
        shifted_t = get_shifted_time(linear_t, shift_val)
        
        t_steps = shifted_t.flip(0) 
        
        # 2. Sampling Loop (Exponential Map)
        for i in range(num_steps):
            t_curr = t_steps[i]
            t_next = t_steps[i+1]
            
            t_batch = torch.full((num_samples,), t_curr, device=device)
            d_cur = model(z, t_batch, y)
            if isinstance(d_cur, tuple): d_cur = d_cur[0]

            unit_z = F.normalize(z, dim=1)
            d_radial = torch.sum(d_cur * unit_z, dim=1, keepdim=True) * unit_z
            d_tangent = d_cur - d_radial 

            dt = t_next - t_curr 
            
            velocity_norm = torch.norm(d_tangent, dim=1, keepdim=True)
            theta = dt * velocity_norm / TRAIN_SCALE 

            tangent_direction = F.normalize(d_tangent, dim=1)
            
            z = torch.cos(theta) * z + torch.sin(theta) * tangent_direction * TRAIN_SCALE

        # 3. Final Rescaling
        z_final = F.normalize(z, dim=1) * VAE_SCALE
        
        # 4. Decode
        vae.decoder.to(device)
        decoded_images = vae.decode(z_final)
        vae.decoder.cpu()
        
        decoded_images = torch.clamp(decoded_images, 0, 1)

        if accelerator.is_main_process:
            grid = make_grid(decoded_images, nrow=4, padding=2)
            grid_np = grid.permute(1, 2, 0).cpu().numpy()
            grid_pil = Image.fromarray((grid_np * 255).astype(np.uint8))
        
            wandb_images.append(
                wandb.Image(grid_pil, caption=f"Step {step} (RFM, Shift={shift_val})")
            )

    if accelerator.is_main_process:
        accelerator.log({"validation_samples": wandb_images}, step=step)
#################################################################################
#                                  Training Loop                                #
#################################################################################

def main(args):
    """
    Trains a new DiT model.
    """
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    config = OmegaConf.load(args.config)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.num_accumulations,
        log_with="wandb"
    )
    # Setup an experiment folder:
    if accelerator.is_main_process:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = args.model.replace("/", "-")  # e.g., DiT-XL/2 --> DiT-XL-2 (for naming folders)
        experiment_dir = f"{args.results_dir}/{experiment_index:03d}-{model_string_name}-riemann"  # Create an experiment folder
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir, accelerator)
        logger.info(f"Experiment directory created at {experiment_dir}")
        # WandB Init
        if args.report_to_wandb:
             accelerator.init_trackers("fm_dit", config=vars(args))
    else:
        logger = create_logger(None, accelerator)

    # Create model:
    assert args.image_size % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    latent_size = args.image_size // 16
    shift_dim = 16*16*1024
    shift_base = 4096
    time_dist_shift = 1

    model = DDT_models[args.model](
        input_size=latent_size,
        num_classes=1000,
        use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024
    )

    rank = accelerator.process_index
    # Note that parameter initialization is done within the DiT constructor
    ema = deepcopy(model).to(accelerator.device)  # Create an EMA of the model for use after training
    requires_grad(ema, False)
    vae = DinoAutoencoderV3_EarlyFusion(
        decoder_cfg=config.decoder,
        dino_cfg=config.dino,
    )

    vae_state = torch.load("ema_model_step_470000.pt", map_location='cpu', weights_only=False)
    vae.load_state_dict(vae_state, strict=True)
    vae.to(accelerator.device)

    logger.info(f"DiT Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant learning rate of 1e-4 in our paper):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0, betas=(0.9, 0.95), fused=True)


    # Setup data:
    transform = transforms.Compose([
        transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])
    if args.batch_size % (accelerator.num_processes * args.num_accumulations) != 0:
        raise ValueError(f"Batch size {args.batch_size} must be divisible by (num_processes {accelerator.num_processes} * num_accumulations {args.num_accumulations}).")
    train_loader, _ = load_imagenet_dataloader(
        dataset_name=config.dataset.name,
        batch_size=args.batch_size // (accelerator.num_processes * args.num_accumulations),
        transform=transform,
        num_workers=config.training.num_workers
    )
    accelerator.wait_for_everyone()

    # -------------------------
    # Resume from checkpoint (if provided)
    # -------------------------
    start_epoch = 0

    base_lr = 2e-4
    final_lr = 2e-5
    final_ratio = final_lr / base_lr if base_lr > 0 else 1.0

    steps_per_epoch = len(train_loader) // (accelerator.num_processes * args.num_accumulations)


    warmup_epochs = 40
    warmup_steps = int(warmup_epochs * steps_per_epoch)

    decay_end_epoch = 800
    decay_end_steps = int(decay_end_epoch * steps_per_epoch)

    warmup_steps = max(warmup_steps, 0)
    decay_end_steps = max(decay_end_steps, warmup_steps)
    total_decay_steps = max(decay_end_steps - warmup_steps, 1)
    warmup_from_zero = False
    for group in opt.param_groups:
        group["lr"] = base_lr
    for group in opt.param_groups:
        group["initial_lr"] = base_lr
    
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            if warmup_from_zero:
                return (step + 1) / warmup_steps
            else:
                return 1.0 # constant lr during warmup
        if step >= decay_end_steps:
            return final_ratio
        progress = (step - warmup_steps) / total_decay_steps
        return 1.0 - (1.0 - final_ratio) * progress
    
    start_epoch = 0
    global_step = start_epoch * steps_per_epoch

    schedl = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda, last_epoch=global_step - 1)

    current_lr = base_lr * lr_lambda(global_step)
    for group in opt.param_groups:
        group["lr"] = current_lr

    model, opt, schedl, train_loader = accelerator.prepare(
        model, opt, schedl, train_loader
    )


    if args.resume is not None:

        accelerator.load_state(args.resume)
        ckpt = torch.load("/path/to/data_root/dinov3_autoencoder/dit_results/009-DDT-XL-1-riemann/checkpoints/0000020.pt", map_location="cpu", weights_only=False)
        ema.load_state_dict(ckpt["ema"], strict=True)
        start_epoch = 20

        if accelerator.is_main_process:
            logger.info(f"Resumed from checkpoint: {args.resume}")
            logger.info(f"Inferred start_epoch = {start_epoch}")



    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode
    train_steps = global_step
    running_loss = 0
    log_steps = 0
    running_norm_b29 = 0.0
    running_norm_b30 = 0.0
    running_norm_final = 0.0
    current_norms = {"b29": 0.0, "b30": 0.0, "final": 0.0}

    def hook_fn_b29(module, inp, out):
        current_norms["b29"] = torch.norm(out, dim=-1).mean().item()

    def hook_fn_b30(module, inp, out):
        current_norms["b30"] = torch.norm(out, dim=-1).mean().item()
        
    def hook_fn_final(module, inp, out):
        current_norms["final"] = torch.norm(out, dim=-1).mean().item()

    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.blocks[-2].register_forward_hook(hook_fn_b29)
    unwrapped_model.blocks[-1].register_forward_hook(hook_fn_b30)
    unwrapped_model.final_layer.register_forward_hook(hook_fn_final)
    # =================================================================

    TRAINING_RADIUS = 32.
    start_time = time()
    

    logger.info(f"Training for {args.epochs} epochs...")
    for epoch in range(start_epoch, args.epochs):
        vae.eval()
        logger.info(f"Beginning epoch {epoch}...")
        for batch in train_loader:
            with accelerator.accumulate(model):
                x = batch['image'].to(accelerator.device)
                y = batch['label'].to(accelerator.device)
                with torch.no_grad():
                    x = vae.encode(x)['patch_tokens'] 
                    x = x.reshape(-1, 16, 16, 1024).permute(0, 3, 1, 2).contiguous()
                    
                    x = F.normalize(x, dim=1) * TRAINING_RADIUS
                    
                    # 2. Time sampling
                    t = torch.rand((x.shape[0], 1, 1, 1), device=accelerator.device)
                    t = time_dist_shift * t / (1 + (time_dist_shift - 1) * t)
                    
                    noises = torch.randn_like(x)
                    unit_x = F.normalize(x, dim=1)
                    
                    noises_proj = torch.sum(noises * unit_x, dim=1, keepdim=True) * unit_x
                    noises_ortho = noises - noises_proj
                    
                    noises = F.normalize(noises_ortho, dim=1) * TRAINING_RADIUS
                    
                    xt, target_v = compute_geodesic_and_velocity(x, noises, t)
                    
                    xt = F.normalize(xt, dim=1) * TRAINING_RADIUS
                    
                with accelerator.autocast():
                    
                    model_kwargs = dict(y=y)
                    model_output = model(xt, t.flatten(), **model_kwargs)
                    if isinstance(model_output, tuple):
                        model_output = model_output[0]

                    # =================================================================
                    # =================================================================
                    running_norm_b29 += current_norms["b29"]
                    running_norm_b30 += current_norms["b30"]
                    running_norm_final += current_norms["final"]
                    # =================================================================

                    unit_xt = F.normalize(xt, dim=1)

                    pred_radial = torch.sum(model_output * unit_xt, dim=1, keepdim=True) * unit_xt
                    pred_tangent = model_output - pred_radial

                    target_radial = torch.sum(target_v * unit_xt, dim=1, keepdim=True) * unit_xt
                    target_tangent = target_v - target_radial

                    loss_tangent = mean_flat((pred_tangent - target_tangent) ** 2)

                    loss_radial = mean_flat((pred_radial) ** 2)

                    lambda_radial = 0.1
                    loss = loss_tangent.mean() + lambda_radial * loss_radial.mean()
                    # ---------------------------------------------------------

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    opt.step()
                    opt.zero_grad()
                    schedl.step()
                    update_ema(ema, accelerator.unwrap_model(model))

                running_loss += loss_tangent.mean().item()
                
                if accelerator.sync_gradients:
                    log_steps += 1
                    train_steps += 1
                    if train_steps % args.log_every == 0:
                        torch.cuda.synchronize()
                        if accelerator.is_main_process:
                            end_time = time()
                            steps_per_sec = log_steps / (end_time - start_time)
                            total_micro_batches = log_steps * accelerator.gradient_accumulation_steps
                            avg_loss = torch.tensor(running_loss / total_micro_batches, device=accelerator.device)
                            
                            # =================================================================
                            # =================================================================
                            avg_norm_b29 = torch.tensor(running_norm_b29 / total_micro_batches, device=accelerator.device)
                            avg_norm_b30 = torch.tensor(running_norm_b30 / total_micro_batches, device=accelerator.device)
                            avg_norm_final = torch.tensor(running_norm_final / total_micro_batches, device=accelerator.device)

                            logger.info(f"(step={train_steps:07d}) Loss: {avg_loss:.4f}, Steps/Sec: {steps_per_sec:.2f}, "
                                        f"Norm_B29: {avg_norm_b29:.1f}, Norm_B30: {avg_norm_b30:.1f}, Norm_Final: {avg_norm_final:.1f}")
                            
                            accelerator.log({
                                "train/avg_loss": avg_loss,
                                "train/norm_block_29": avg_norm_b29,
                                "train/norm_block_30": avg_norm_b30,
                                "train/norm_final_layer": avg_norm_final,
                            }, step=train_steps)
                            
                            running_loss = 0
                            running_norm_b29 = 0.0
                            running_norm_b30 = 0.0
                            running_norm_final = 0.0
                            # =================================================================
                            
                            log_steps = 0
                            start_time = time()
                            
                    if train_steps % args.val_every == 0 and accelerator.is_main_process:
                        log_validation(ema, vae, accelerator, train_steps, stats, args)
        if (epoch + 1) % args.ckpt_every == 0:
            if accelerator.is_main_process:
                checkpoint = {
                    "ema": ema.state_dict(),
                    "args": args
                }
                accelerator.save_state(f"{checkpoint_dir}/accelerator_resume/")
                checkpoint_path = f"{checkpoint_dir}/{epoch + 1:07d}.pt"
                torch.save(checkpoint, checkpoint_path)
                logger.info(f"Saved checkpoint to {checkpoint_path}")

    model.eval()  # important! This disables randomized embedding dropout
    # do any sampling/FID calculation/etc. with ema (or model) in eval mode ...

    logger.info("Done!")


if __name__ == "__main__":
    # Default args here will train DiT-XL/2 with the hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="dit_results")
    parser.add_argument("--model", type=str, default="DDT-XL/1")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-accumulations", type=int, default=2)
    parser.add_argument("--global-seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=5)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument('--report_to_wandb', action='store_true')
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume from.")
    parser.add_argument('--config', type=str, default='config_stage2.yaml', help='Path to the config file.')
    args = parser.parse_args()
    main(args)