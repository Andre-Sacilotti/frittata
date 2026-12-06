#!/bin/bash
cd /home/andre/strata/wt/strata-qwen4-perf
export STRATA_ADAPT_LAG=2 STRATA_ATTN_DAILY=1 STRATA_SIDE_MIXER=2 STRATA_GR_UP75=1 STRATA_GU_SWIGLU=1 STRATA_QSA_ROWS=1 STRATA_B6_MMVQ_ROWS=1 STRATA_DEQUANT_SIDE=1 STRATA_LFUSE=1 STRATA_PLE_COMPACT=1 STRATA_PLE_COPY_STREAM=1 STRATA_PF_FUSED_KQ=1 STRATA_HC_UPMIX=1 STRATA_Q80_ROWS1=1 STRATA_EXP_MODE=8
S=/tmp/claude-1000/-home-andre-strata/2555e29c-7226-496d-8a69-eaca1d30e78b/scratchpad
for T in 1 2 3 4; do
  printf "ch4      "; bench-perf/exp_bench $T 40 50 $S/ex6_T${T}_ref.bin
  for c in 1 2; do
    printf "ch%s      " $c; STRATA_EXP_CH=$c bench-perf/exp_bench $T 40 50 $S/ex6_T${T}_x.bin; cmp -s $S/ex6_T${T}_ref.bin $S/ex6_T${T}_x.bin && echo "   bitwise" || echo "   OUTPUTS DIFFER"
  done
done
