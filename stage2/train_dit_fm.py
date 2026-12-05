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
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
os.environ["TRITON_CACHE_DIR"] = "/path/to/workspace/.triton_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/path/to/workspace/.torchinductor_cache"
from utils import load_imagenet_dataloader

from lightningdit import LightningDiT_models
from model import DinoAutoencoderV3_EarlyFusion
from samplers import euler_sampler
import torch.nn.functional as F
from PIL import Image
from torchvision.utils import make_grid
import wandb


#################################################################################
#                             Training Helper Functions                         #
#################################################################################

@torch.no_grad()
def update_ema(ema_model, model, decay=0.995):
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
def log_validation(model, vae, accelerator, step, args, latent_mean, latent_std):
    logger = logging.getLogger(__name__)
    model.eval()
    vae.eval()
    
    device = accelerator.device
    num_samples = 8
    image_size = args.image_size // 16 
    in_channels = 1024
    
    z = torch.randn(num_samples, in_channels, image_size, image_size, device=device)
    
    fixed_labels = [207, 981, 985, 11, 817, 292, 404, 933]
    y = torch.tensor(fixed_labels, device=device, dtype=torch.long)
    
    num_steps = 50
    linear_t = torch.linspace(0, 1, num_steps + 1, device=device)
    
    wandb_images = []
    
    z = euler_sampler(model, z, y, 50, timestep_shift=8.)

    mean_view = latent_mean.transpose(1, 2).reshape(1, 1024, 16, 16)
    std_view = latent_std.transpose(1, 2).reshape(1, 1024, 16, 16)

    z_final = z * std_view + mean_view
    z_final = z_final.to(torch.float32)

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
            wandb.Image(grid_pil, caption=f"Step {step} (FM, Shift=8")
            )

    if accelerator.is_main_process:
        accelerator.log({f"validation_samples/": wandb_images}, step=step)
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
        experiment_dir = f"{args.results_dir}/{experiment_index:03d}-{model_string_name}-flowmatching"  # Create an experiment folder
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

    model = LightningDiT_models[args.model](
        input_size=latent_size,
        num_classes=1000,
        use_qknorm=False, use_swiglu=True, use_rope=True, use_rmsnorm=True,
        wo_shift=False, in_channels=1024
    )
    # Note that parameter initialization is done within the DiT constructor
    ema = deepcopy(model).to(accelerator.device)  # Create an EMA of the model for use after training
    requires_grad(ema, False)
    vae = DinoAutoencoderV3_EarlyFusion(
        decoder_cfg=config.decoder,
        dino_cfg=config.dino,
    )

    vae_state = torch.load("/path/to/data_root/dinov3_autoencoder/ema_model_step_43000.pt", map_location='cpu', weights_only=False)
    vae.load_state_dict(vae_state, strict=True)
    vae.to(accelerator.device)

    logger.info(f"DiT Parameters: {sum(p.numel() for p in model.parameters()):,}")
 
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0, betas=(0.9, 0.95), fused=True)

    if args.batch_size % (accelerator.num_processes * args.num_accumulations) != 0:
        raise ValueError(f"Batch size {args.batch_size} must be divisible by (num_processes {accelerator.num_processes} * num_accumulations {args.num_accumulations}).")
    train_loader, _ = load_imagenet_dataloader(
        dataset_name=config.dataset.name,
        batch_size=args.batch_size // (accelerator.num_processes * args.num_accumulations),
        num_workers=config.training.num_workers,
        is_dit_training=True
    )
    accelerator.wait_for_everyone()

    # -------------------------
    # Resume from checkpoint (if provided)
    # -------------------------
    

    model, opt, train_loader = accelerator.prepare(
        model, opt, train_loader
    )


    steps_per_epoch = len(train_loader) // (args.num_accumulations)
    start_epoch = 0
    global_step = 0


    if args.resume is not None:

        accelerator.load_state(args.resume)
        ckpt = torch.load("/path/to/data_root/dinov3_autoencoder/dit_results/033-LightningDiT-XL-1-flowmatching/checkpoints/0000020_ema0995.pt", map_location="cpu", weights_only=False)
        ema.load_state_dict(ckpt["ema"], strict=True)
        start_epoch = 20
        global_step = steps_per_epoch * start_epoch

        if accelerator.is_main_process:
            logger.info(f"Resumed from checkpoint: {args.resume}")
            logger.info(f"Inferred start_epoch = {start_epoch}")


    stats = torch.load("stats_all_element.pt")
    latent_mean = stats['mean'].to(accelerator.device).view(1, 256, 1024)
    latent_std = stats['std'].to(accelerator.device).view(1, 256, 1024)

    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode
 
    train_steps = global_step
    running_loss = 0
    log_steps = 0
    running_stats = {}
    # =================================================================

    start_time = time()


    logger.info(f"Training for {args.epochs} epochs...")
    for epoch in range(start_epoch, args.epochs):
        vae.eval()
        logger.info(f"Beginning epoch {epoch}...")
        for batch in train_loader:
            model.train()
            with accelerator.accumulate(model):
                x = batch['image'].to(accelerator.device)
                y = batch['label'].to(accelerator.device)
                with torch.no_grad():
                    x = (vae.encode(x)['patch_tokens'] - latent_mean) / latent_std
                    x = x.reshape(-1, 16, 16, 1024).permute(0, 3, 1, 2).contiguous()
                    

                with accelerator.autocast():

                    t = torch.sigmoid(torch.randn((x.shape[0], 1, 1, 1), device=accelerator.device))
                    t = t.clamp(0.0, 0.999)
                    t = 8 * t / (1 + (8 - 1) * t)

                    noises = torch.randn_like(x)
                    model_kwargs = dict(y=y)

                    model_input = (1 - t) * x + t * noises
                    model_target = noises - x
                    model_output = model(model_input, t.flatten(), **model_kwargs)
                    batch_stats = {}
                    feature_penalty = 0
                    
                    if isinstance(model_output, tuple):
                        if len(model_output) == 3:
                            model_output, batch_stats, feature_penalty = model_output
                        else:
                            model_output, batch_stats = model_output
                    
                    if batch_stats:
                        for k, v in batch_stats.items():
                            running_stats[k] = running_stats.get(k, 0.0) + v
     

                model_output = model_output.float()
                model_target = model_target.float()
                loss_mse = mean_flat((model_output - model_target) ** 2).mean()
                
                loss = loss_mse.mean()
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    opt.step()
                    opt.zero_grad()
                    update_ema(ema, accelerator.unwrap_model(model), decay=0.995)

                running_loss += loss_mse.mean().item()
                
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
                            

                            logger.info(f"(step={train_steps:07d}) Loss: {avg_loss:.4f}, Steps/Sec: {steps_per_sec:.2f}")
                            
                            log_dict = {
                                "train/avg_loss": avg_loss,
                            }
                            
                            # =========================================================
                            # =========================================================
                            if running_stats:
                                for k, accumulated_val in running_stats.items():
                                    log_dict[f"debug/{k}"] = accumulated_val / total_micro_batches
                            # =========================================================

                            accelerator.log(log_dict, step=train_steps)
                            
                            running_loss = 0.
                            running_stats = {}
                            # =================================================================
                            
                            log_steps = 0
                            start_time = time()

                    if train_steps % args.val_every == 0 and accelerator.is_main_process:
                        ema.eval()
                        log_validation(ema, vae, accelerator, train_steps, args, latent_mean=latent_mean, latent_std=latent_std)
        if (epoch + 1) % args.ckpt_every == 0:
            if accelerator.is_main_process:
                accelerator.save_state(f"{checkpoint_dir}/accelerator_resume/")
                
                checkpoint_ema = {
                    "ema": ema.state_dict(),
                    "args": args
                }
                checkpoint_path_ema = f"{checkpoint_dir}/{epoch + 1:07d}_ema0995.pt"
                torch.save(checkpoint_ema, checkpoint_path_ema)
                
                
                logger.info(f"Saved checkpoints to {checkpoint_path_ema}")

    model.eval()  # important! This disables randomized embedding dropout
    # do any sampling/FID calculation/etc. with ema (or model) in eval mode ...

    logger.info("Done!")


if __name__ == "__main__":
    # Default args here will train DiT-XL/2 with the hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="dit_results")
    parser.add_argument("--model", type=str, default="LightningDiT-XL/1")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=81)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-accumulations", type=int, default=1)
    parser.add_argument("--global-seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument('--report_to_wandb', action='store_true')
    parser.add_argument("--resume", type=str, default="/path/to/data_root/dinov3_autoencoder/dit_results/033-LightningDiT-XL-1-flowmatching/checkpoints/accelerator_resume", help="Path to checkpoint .pt to resume from.")
    parser.add_argument('--config', type=str, default='config_stage2.yaml', help='Path to the config file.')
    args = parser.parse_args()
    main(args)