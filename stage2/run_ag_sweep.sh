#!/bin/bash
# Sweep Auto-Guidance scale (ag_scale) using 10k-sample gFID evaluations to select candidate scales
# prior to full 50k-sample evaluation (run_ag_final.sh).
cd /path/to/data_root/dinov3_autoencoder
PY=python
STRONG=dit_results/012-LightningDiT-XL-1-riemann-qknorm/checkpoints/0001000_ema0995.pt
WEAK=dit_results/015-LightningDiT-S-1-riemann-qknorm/checkpoints/0000020_ema0995.pt
SPC=10   # samples per class -> 10k total
RES=logs/ag_sweep_results.txt
: > "$RES"
echo "ag_scale,gFID(10k)" >> "$RES"
for S in 1.0 1.1 1.2 1.3 1.5; do
  echo "=== ag_scale=$S ==="
  L=logs/ag_sweep_s${S}.log
  $PY eval_dit_ag.py --ckpt "$STRONG" --weak-ckpt "$WEAK" \
    --weak_model "LightningDiT-S/1" --model "LightningDiT-XL/1" \
    --image-size 256 --ag-scale "$S" --samples-per-class $SPC \
    --batch-size 32 --num-gpus 4 > "$L" 2>&1
  FID=$(grep -E "^FID:" "$L" | tail -1 | awk '{print $2}')
  echo "$S,$FID" >> "$RES"
  echo "ag_scale=$S -> gFID(10k)=$FID"
done
echo "SWEEP_DONE"
cat "$RES"
