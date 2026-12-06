#!/bin/bash
cd /home/andre/strata/wt/strata-qwen4-perf
export STRATA_ADAPT_LAG=2 STRATA_ATTN_DAILY=1 STRATA_SIDE_MIXER=2 STRATA_GR_UP75=1 STRATA_GU_SWIGLU=1 STRATA_QSA_ROWS=1 STRATA_B6_MMVQ_ROWS=1 STRATA_DEQUANT_SIDE=1 STRATA_LFUSE=1 STRATA_PLE_COMPACT=1 STRATA_PLE_COPY_STREAM=1 STRATA_PF_FUSED_KQ=1 STRATA_HC_UPMIX=1 STRATA_Q80_ROWS1=1 STRATA_EXP_MODE=8 STRATA_B6_WARP=4
S=/tmp/claude-1000/-home-andre-strata/2555e29c-7226-496d-8a69-eaca1d30e78b/scratchpad
for shp in "2048 8192" "2048 4096"; do
  set -- $shp
  printf "b6 warp       "; bench-perf/gemv_bench q5k $1 $2 2 40 30 $S/gv_ref.bin
  printf "il table      "; bench-perf/gemv_bench q5k_il $1 $2 2 40 30 $S/gv_x.bin; cmp -s $S/gv_ref.bin $S/gv_x.bin || echo "   OUTPUTS DIFFER"
  for pf in 2 3 4 5 6; do printf "il pf=%s r1    " $pf; STRATA_MMVQ_IL_PF=$pf STRATA_MMVQ_IL_ROWS="13:2:1,1,1,1,1" bench-perf/gemv_bench q5k_il $1 $2 2 40 30 $S/gv_x.bin; cmp -s $S/gv_ref.bin $S/gv_x.bin || echo "   OUTPUTS DIFFER"; done
  for r in 2 4; do printf "il r%s         " $r; STRATA_MMVQ_IL_ROWS="13:2:$r,$r,$r,$r,$r" bench-perf/gemv_bench q5k_il $1 $2 2 40 30 $S/gv_x.bin; cmp -s $S/gv_ref.bin $S/gv_x.bin || echo "   OUTPUTS DIFFER"; done
  for r in 2 4; do printf "il pf=3 r%s    " $r; STRATA_MMVQ_IL_PF=3 STRATA_MMVQ_IL_ROWS="13:2:$r,$r,$r,$r,$r" bench-perf/gemv_bench q5k_il $1 $2 2 40 30 $S/gv_x.bin; cmp -s $S/gv_ref.bin $S/gv_x.bin || echo "   OUTPUTS DIFFER"; done
done
