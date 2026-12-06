#!/bin/bash
cd /home/andre/strata/wt/strata-qwen4-perf
export STRATA_ADAPT_LAG=2 STRATA_ATTN_DAILY=1 STRATA_SIDE_MIXER=2 STRATA_GR_UP75=1 STRATA_GU_SWIGLU=1 STRATA_QSA_ROWS=1 STRATA_B6_MMVQ_ROWS=1 STRATA_DEQUANT_SIDE=1 STRATA_LFUSE=1 STRATA_PLE_COMPACT=1 STRATA_PLE_COPY_STREAM=1 STRATA_PF_FUSED_KQ=1 STRATA_HC_UPMIX=1 STRATA_Q80_ROWS1=1 STRATA_EXP_MODE=8 STRATA_B6_WARP=4
for T in 3 4; do for shp in "2048 8192" "2048 4096"; do
  set -- $shp
  printf "b6 warp       "; STRATA_MMVQ_IL_ROWS="13:$T:0,0,0,0,0" bench-perf/gemv_bench q5k_il $1 $2 $T 40 30
  printf "il table      "; bench-perf/gemv_bench q5k_il $1 $2 $T 40 30
  printf "il pf=3 r2    "; STRATA_MMVQ_IL_PF=3 STRATA_MMVQ_IL_ROWS="13:$T:2,2,2,2,2" bench-perf/gemv_bench q5k_il $1 $2 $T 40 30
  printf "il pf=3 r1    "; STRATA_MMVQ_IL_PF=3 STRATA_MMVQ_IL_ROWS="13:$T:1,1,1,1,1" bench-perf/gemv_bench q5k_il $1 $2 $T 40 30
  printf "il pf=4 r1    "; STRATA_MMVQ_IL_PF=4 STRATA_MMVQ_IL_ROWS="13:$T:1,1,1,1,1" bench-perf/gemv_bench q5k_il $1 $2 $T 40 30
  printf "il pf=3 tbl   "; STRATA_MMVQ_IL_PF=3 bench-perf/gemv_bench q5k_il $1 $2 $T 40 30
done; done
printf "T2 rows-env check: "; STRATA_MMVQ_IL_ROWS="13:2:0,0,0,0,0" bench-perf/gemv_bench q5k_il 2048 8192 2 40 30
