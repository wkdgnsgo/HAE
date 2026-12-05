import torch
from tqdm import tqdm
import wandb
import os
import argparse
import torch.nn.functional as F
import math
from torch.optim import AdamW
from torchvision.utils import make_grid
from accelerate import Accelerator
from omegaconf import OmegaConf
import lpips
from torchvision import transforms
from PIL import Image

# --- Custom Modules ---
from model import DinoAutoencoderV3_EarlyFusion 
from utils import load_imagenet_dataloader, DiffAug
from dinodisc import DinoDisc

# -------------------------------------------------------------------------
# EMA Class
# -------------------------------------------------------------------------
class EMA:
    def __init__(self, model, decay=0.9975):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.register(model)

    def register(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]

    def restore(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, state_dict):
        if self.shadow:
            device = next(iter(self.shadow.values())).device
            for k, v in state_dict.items():
                if k in self.shadow:
                    state_dict[k] = v.to(device)
        self.shadow = state_dict

# -------------------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------------------
def compute_adaptive_weight(loss_rec, loss_gan, last_layer, accelerator):
    rec_grads = torch.autograd.grad(loss_rec, last_layer, retain_graph=True, allow_unused=True)[0]
    gan_grads = torch.autograd.grad(loss_gan, last_layer, retain_graph=True, allow_unused=True)[0]

    if rec_grads is None or gan_grads is None:
        return torch.tensor(0.0, device=accelerator.device)

    d_rec = torch.linalg.norm(rec_grads)
    d_gan = torch.linalg.norm(gan_grads)
    
    lambda_weight = d_rec / (d_gan + 1e-6)
    
    lambda_weight = torch.clamp(lambda_weight, 0.0, 1e4).detach()
    
    return lambda_weight



# -------------------------------------------------------------------------
# Main Training Loop
# -------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Train dino autoencoder with GAN (Stage 3).')
    parser.add_argument('--config', type=str, default='config_stage2.yaml', help='Path to the config file.')
    parser.add_argument('--resume_from_checkpoint', type=str, default="/path/to/data_root/dinov3_autoencoder/output_gan_tau55/legacy/checkpoint_step_43000.pt")
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    
    accelerator = Accelerator(
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        mixed_precision=config.training.mixed_precision,
        log_with="wandb" if config.training.enable_wandb else None,
    )

    if accelerator.is_main_process:
        os.makedirs(config.experiment.output_dir, exist_ok=True)
        if config.training.enable_wandb:
            accelerator.init_trackers(
                project_name=config.experiment.project,
                config=OmegaConf.to_container(config, resolve=True),
                init_kwargs={"wandb": {"name": config.experiment.name + "_Stage3"}}
            )

    # --- 1. Model Initialization ---
    model = DinoAutoencoderV3_EarlyFusion(
        decoder_cfg=config.decoder,
        dino_cfg=config.dino,
        train_cnn_embedder=False
    )
    disc_aug = DiffAug(prob=1.0, cutout=0.0)

    ckpt = torch.load("/path/to/data_root/dinov3_autoencoder/ema_model_step_43000.pt", map_location="cpu")
    model.load_state_dict(ckpt, strict=True)
    
    for param in model.dino_model.parameters():
        param.requires_grad = False
    
    for param in model.decoder.parameters():
        param.requires_grad = True

    if accelerator.is_main_process:
        dec_params = sum(p.numel() for p in model.decoder.parameters() if p.requires_grad)
        enc_params = sum(p.numel() for p in model.dino_model.parameters() if p.requires_grad)
        print(f"Trainable Params - Decoder: {dec_params}, Encoder: {enc_params} (Should be 0)")


    discriminator = DinoDisc(
        device=accelerator.device,
        dino_hub_repo="facebookresearch/dino",
        dino_hub_model_name="dino_vits8",
        ks=config.discriminator.ks if hasattr(config, "discriminator") and hasattr(config.discriminator, "ks") else 9,
        recipe="S_8",
    )

    # --- 2. Dataloaders & Optimizers ---
    train_loader, val_loader = load_imagenet_dataloader(
        dataset_name=config.dataset.name,
        batch_size=config.training.batch_size // (accelerator.num_processes * config.training.gradient_accumulation_steps),
        num_workers=config.training.num_workers
    )
    
    optimizer_g = AdamW(model.decoder.parameters(), lr=5e-5, betas=(0.5, 0.9), weight_decay=0.0, fused=True)
    optimizer_d = AdamW(discriminator.parameters(), lr=5e-5, betas=(0.5, 0.9), weight_decay=0.0, fused=True)

    lpips_loss_fn = lpips.LPIPS(net='vgg').to(accelerator.device)
    

    model, discriminator, optimizer_g, optimizer_d, train_loader, val_loader = accelerator.prepare(
        model, discriminator, optimizer_g, optimizer_d, train_loader, val_loader
    )

    ema_model = EMA(accelerator.unwrap_model(model))
    accelerator.register_for_checkpointing(ema_model)
    global_step = 0

    # --- 3. Resume Checkpoint ---
    if args.resume_from_checkpoint:
        try:
            accelerator.load_state(args.resume_from_checkpoint)
            global_step = int(args.resume_from_checkpoint.split('_')[-1].split('.')[0])
            ckpt = torch.load("/path/to/data_root/dinov3_autoencoder/ema_model_step_43000.pt", map_location="cpu")
            ema_model.load_state_dict(ckpt, weights_only=False)
        except Exception as e:
            model_path = os.path.join(args.resume_from_checkpoint, "pytorch_model.bin")
            if not os.path.exists(model_path):
                model_path = os.path.join(args.resume_from_checkpoint, "model.safetensors")
            
            if os.path.exists(model_path):
                if model_path.endswith(".safetensors"):
                    from safetensors.torch import load_file
                    state_dict = load_file(model_path, device="cpu")
                else:
                    state_dict = torch.load(model_path, map_location="cpu")
                
                accelerator.unwrap_model(model).load_state_dict(state_dict)

            try:
                global_step = int(args.resume_from_checkpoint.split('_')[-1].split('.')[0])
            except:
                global_step = 0
    start_epoch = 2
    
    # --- 4. Training Loop ---
    start_adv_epoch = config.training.get('start_adv_epoch', 2)
    start_d_step = config.training.get('disc_start', 5000)
    imagenet_norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    
    fixed_val_images = None
    if accelerator.is_main_process and config.training.enable_wandb:
        try:
            fixed_val_images = next(iter(val_loader))['image'][:10].to(accelerator.device)
        except: pass

    for epoch in range(start_epoch, config.training.epochs):
        model.train()
        discriminator.train()
        is_d_active = (epoch >= 0)
        is_gan_active = (epoch >= 2)

        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}", disable=not accelerator.is_main_process)):
            model.train()
            discriminator.eval()
            with accelerator.accumulate(model, discriminator):
                images = batch['image']
                images_norm = (images * 2) - 1 
                images_imagenet_norm = imagenet_norm(images)

                # =========================================================
                # =========================================================
                for param in discriminator.parameters():
                    param.requires_grad = False

                with accelerator.autocast():
                    reconstructed_images, _ = model(images_imagenet_norm)
                    recon_norm = (reconstructed_images * 2) - 1
                    
                    loss_l1 = F.l1_loss(reconstructed_images, images)
                    loss_lpips = lpips_loss_fn(recon_norm, images_norm).mean()
                    loss_rec = config.losses.reconstruction_weight * loss_l1 + config.losses.perceptual_weight * loss_lpips

                    if is_gan_active:
                        discriminator.eval()
                        fake_aug_g = disc_aug.aug(recon_norm)
                        fake_logits = discriminator(fake_aug_g)
                        loss_gan_g = -torch.mean(fake_logits)
                    else:
                        loss_gan_g = torch.tensor(0.0, device=accelerator.device)

                if is_gan_active:
                    last_layer = accelerator.unwrap_model(model).decoder.project_out.op_list[-1].conv.weight
                    
                    lambda_gan = compute_adaptive_weight(loss_l1, loss_gan_g, last_layer, accelerator)
                    # -------------------------
                    
                    loss_g_total = loss_rec + (config.losses.disc_weight * lambda_gan * loss_gan_g)
                else:
                    loss_g_total = loss_rec
                    lambda_gan = torch.tensor(0.0, device=accelerator.device)
          
                accelerator.backward(loss_g_total)
                optimizer_g.step()
                optimizer_g.zero_grad()
                # =========================================================
                # =========================================================
                if is_d_active:
                    for param in discriminator.parameters():
                        param.requires_grad = True
                    
                    discriminator.train()

                    with torch.no_grad():
                        with accelerator.autocast():
                            recon_disc, _ = model(images_imagenet_norm)
                            recon_disc_normed = (recon_disc * 2) - 1

                    with accelerator.autocast():
                        real_aug = disc_aug.aug(images_norm)
                        
                        fake_clamped = recon_disc_normed.clamp(-1.0, 1.0)
                        fake_discretized = torch.round((fake_clamped + 1.0) * 127.5) / 127.5 - 1.0
                        fake_aug_det = disc_aug.aug(fake_discretized)

                        real_out = discriminator(real_aug)
                        fake_out = discriminator(fake_aug_det)
                        
                        loss_d_real = torch.mean(F.relu(1. - real_out))
                        loss_d_fake = torch.mean(F.relu(1. + fake_out))
                        loss_d = 0.5 * (loss_d_real + loss_d_fake)

                    accelerator.backward(loss_d)
                    optimizer_d.step()
                    optimizer_d.zero_grad()
                else:
                    loss_d = torch.tensor(0.0, device=accelerator.device)

            # =========================================================
            # =========================================================
            if accelerator.sync_gradients:
                global_step += 1
                ema_model.update(accelerator.unwrap_model(model))
                
                if accelerator.is_main_process:
                    logs = {
                        "loss_g": loss_g_total.item(),
                        "loss_l1": loss_l1.item(),
                        "loss_lpips": loss_lpips.item(),
                        "loss_d": loss_d.item(),
                        "loss_gan": loss_gan_g.item(),
                        "lambda_gan": lambda_gan.item(),
                    }

                    accelerator.log(logs, step=global_step)

                    if global_step % config.training.log_reconstruction_every_n_steps == 0:
                        unwrapped_model = accelerator.unwrap_model(model)
                        ema_model.apply_shadow(unwrapped_model)
                        unwrapped_model.eval()
                        
                        with torch.no_grad():
                            if fixed_val_images is not None:
                                inp_imgs = imagenet_norm(fixed_val_images)
                                recon_clean, _ = unwrapped_model(inp_imgs)
                                clean_tokens = unwrapped_model.encode(inp_imgs)['patch_tokens']
                                
                                B, N, C = clean_tokens.shape
                                H = W = int(N**0.5)
                                latent_clean = clean_tokens.permute(0, 2, 1).contiguous().reshape(B, C, H, W)
                                
                                noise = 0. * torch.randn_like(latent_clean)
                                latent_noisy = latent_clean + noise
                                recon_noisy = unwrapped_model.decode(latent_noisy)
                                vis_tensor = torch.cat([
                                    fixed_val_images,           
                                    recon_clean.clamp(0, 1),    
                                    recon_noisy.clamp(0, 1)
                                ], dim=0)
                                
                                grid = make_grid(vis_tensor, nrow=fixed_val_images.shape[0], normalize=False)
                                
                                accelerator.log({
                                    "Reconstructions_EMA": wandb.Image(
                                        grid, 
                                        caption=f"Top: Real, Mid: Clean, Bot: Spherical Noise (Tau=1.2)"
                                    )
                                }, step=global_step)
                        
                        ema_model.restore(unwrapped_model)
                        unwrapped_model.train()

                    if global_step > 0 and global_step % config.training.checkpoint_every_n_steps == 0:
                        path = os.path.join(config.experiment.output_dir, f"checkpoint_step_{global_step}.pt")
                        accelerator.save_state(path)
                        
                        unwrapped_model = accelerator.unwrap_model(model)
                        ema_model.apply_shadow(unwrapped_model)
                        
                        ema_save_path = os.path.join(config.experiment.output_dir, f"ema_model_step_{global_step}.pt")
                        torch.save(unwrapped_model.state_dict(), ema_save_path)
                        
                        ema_model.restore(unwrapped_model)

    if accelerator.is_main_process and config.training.enable_wandb:
        accelerator.end_training()

if __name__ == "__main__":
    main()