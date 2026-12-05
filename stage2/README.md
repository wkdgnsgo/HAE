# stage2

Latent diffusion (image generation) code for HAE: Riemannian flow matching DiT (LightningDiT-XL/1 with QK-Norm) trained on HAE latents, plus evaluation, auto-guidance and analysis scripts.

- Training: `train_dit_riemann.py`, `lightningdit.py`, `DDT.py`, `samplers.py`, `config_stage2.yaml`, `build_latent_cache.py`, `latent_cache_dataset.py`, `launch_*.sh`, `cache_then_train_ddt.sh`
- Evaluation and sampling: `eval_*.py`, `inference*.py`, `evaluator.py`, `create_stat*.py`, `run_ag_*.sh`
- Analysis: `analysis*.py`, `investigation.py`, `recon*.py`

Machine-specific paths are written as `/path/to/...` placeholders; set them before use. Checkpoints are not included.
