#!/bin/bash
# Grid sweep over weak-model checkpoint epochs and Auto-Guidance scales (10k samples per point)
# following Karras et al. prior to full 50k-sample evaluation (run_ag_weak_final.sh).
cd /path/to/data_root/dinov3_autoencoder
PY=python
STRONG=dit_results/012-LightningDiT-XL-1-riemann-qknorm/checkpoints/0001000_ema0995.pt
WDIR=dit_results/015-LightningDiT-S-1-riemann-qknorm/checkpoints
RES=logs/ag_weak_sweep_results.txt
: > "$RES"
echo "weak_ep,ag_scale,gFID(10k)" >> "$RES"
for EP in 0000005 0000010 0000015 0000020; do
  for S in 1.05 1.1 1.2; do
    echo "=== weak=$EP scale=$S ==="
    L=logs/ag_weak_${EP}_s${S}.log
    $PY eval_dit_ag.py --ckpt "$STRONG" --weak-ckpt "$WDIR/${EP}_ema0995.pt" \
      --weak_model "LightningDiT-S/1" --model "LightningDiT-XL/1" \
      --image-size 256 --ag-scale "$S" --samples-per-class 10 \
      --batch-size 32 --num-gpus 4 > "$L" 2>&1
    FID=$(grep -E "^FID:" "$L" | tail -1 | awk '{print $2}')
    echo "$EP,$S,$FID" >> "$RES"
    echo "weak_ep=$EP scale=$S -> gFID(10k)=$FID"
  done
done
echo "WEAK_SWEEP_DONE"
cat "$RES"
