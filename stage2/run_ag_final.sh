#!/bin/bash
# Final 50k-sample auto-guidance gFID at the top scales from the sweep (1.1, 1.2).
cd /path/to/data_root/dinov3_autoencoder
PY=python
STRONG=dit_results/012-LightningDiT-XL-1-riemann-qknorm/checkpoints/0001000_ema0995.pt
WEAK=dit_results/015-LightningDiT-S-1-riemann-qknorm/checkpoints/0000020_ema0995.pt
RES=logs/ag_final_results.txt
: > "$RES"
echo "ag_scale,gFID(50k)" >> "$RES"
for S in 1.1 1.2; do
  echo "=== FINAL ag_scale=$S (50k) ==="
  L=logs/ag_final_s${S}.log
  $PY eval_dit_ag.py --ckpt "$STRONG" --weak-ckpt "$WEAK" \
    --weak_model "LightningDiT-S/1" --model "LightningDiT-XL/1" \
    --image-size 256 --ag-scale "$S" --samples-per-class 50 \
    --batch-size 32 --num-gpus 4 > "$L" 2>&1
  FID=$(grep -E "^FID:" "$L" | tail -1 | awk '{print $2}')
  echo "$S,$FID" >> "$RES"
  echo "FINAL ag_scale=$S -> gFID(50k)=$FID"
done
echo "FINAL_DONE"
cat "$RES"
