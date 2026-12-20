#!/bin/bash
# Final 50k gFID at the best weak checkpoints from the grid (ep10@1.1, ep15@1.1).
cd /path/to/data_root/dinov3_autoencoder
PY=python
STRONG=dit_results/012-LightningDiT-XL-1-riemann-qknorm/checkpoints/0001000_ema0995.pt
WDIR=dit_results/015-LightningDiT-S-1-riemann-qknorm/checkpoints
RES=logs/ag_weak_final_results.txt; : > "$RES"
echo "weak_ep,ag_scale,gFID(50k)" >> "$RES"
for EP in 0000010 0000015; do
  L=logs/ag_weak_final_${EP}_s1.1.log
  echo "=== FINAL weak=$EP scale=1.1 (50k) ==="
  $PY eval_dit_ag.py --ckpt "$STRONG" --weak-ckpt "$WDIR/${EP}_ema0995.pt" \
    --weak_model "LightningDiT-S/1" --model "LightningDiT-XL/1" \
    --image-size 256 --ag-scale 1.1 --samples-per-class 50 \
    --batch-size 32 --num-gpus 4 > "$L" 2>&1
  FID=$(grep -E "^FID:" "$L" | tail -1 | awk '{print $2}')
  echo "$EP,1.1,$FID" >> "$RES"
  echo "FINAL weak=$EP scale=1.1 -> gFID(50k)=$FID"
done
echo "WEAK_FINAL_DONE"
cat "$RES"
