#!/bin/bash
# the INT8 tensor-core GEMM (dense_i8_tc) at 2..8 columns against the best dot-product kernel, Qwen4 shapes, GPU1
cd /home/andre/strata/wt/strata-qwen4-solo
S=/tmp/claude-1000/s/294722349171/scratchpad/df2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 STRATA_B6_MMVQ_ROWS=1 STRATA_B6_WARP=4 STRATA_B6_WARP_WIDE=1
B=build-solo/bench/gemv_bench
ROWS="13:2:0,0,2,2,2;13:3:0,0,2,2,2;13:4:0,0,2,2,2;13:5:0,0,2,2,2;13:6:0,0,2,2,2;13:7:2,0,2,2,2;13:8:2,0,2,2,2;14:5:0,0,0,0,2;14:6:0,0,0,0,2;14:7:0,0,0,0,1;14:8:0,0,0,0,1"
for shp in "q5k 2048 8192 40" "q5k 2048 4096 40" "q5k 512 2048 40" "q6k 2048 248320 3" "q8_0 2048 8192 40" "q8_0 4096 2048 40" "q8_0 8192 256 40" "q8_0 256 8192 40"; do
  set -- $shp; ty=$1 ni=$2 no=$3 L=$4
  for T in 2 3 4 5 6 8; do
    a=$(STRATA_MMVQ_IL_PF=3 STRATA_MMVQ_IL_PF_WIDE=3,3,0,0 STRATA_MMVQ_IL_ROWS="$ROWS" $B $( [[ $ty == q8_0 ]] && echo q8_0_gen || echo ${ty}_il ) $ni $no $T $L 20 $S/gv_ref.bin 2>&1 | grep -o "[0-9.]* us per call")
    b=$(STRATA_DENSE_I8_TC_MIN_T=2 $B ${ty}_gen $ni $no $T $L 20 $S/gv_x.bin 2>&1 | grep -o "[0-9.]* us per call")
    d=$(/home/andre/anaconda3/bin/python3 -I -c "
import numpy as np; a=np.fromfile('$S/gv_ref.bin',np.float32); b=np.fromfile('$S/gv_x.bin',np.float32)
print('same' if (a==b).all() else 'max rel diff %.1e' % (np.abs(a-b).max()/max(np.abs(a).max(),1e-30)))")
    echo "$ty $ni -> $no T=$T  best-dot: $a   tensor-core: $b   ($d)"
  done
done
