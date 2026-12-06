#!/bin/bash
cd /home/andre/strata/wt/strata-qwen4-perf
S=/tmp/claude-1000/-home-andre-strata/2555e29c-7226-496d-8a69-eaca1d30e78b/scratchpad
for T in 1 2 3 4; do
  printf "default          "; STRATA_GR_DOWN_RPW=4 bench-perf/hc_bench $T 40 80 $S/hc4_T${T}_ref.bin | sed 's/ (best.*reads)//'
  printf "RPW1 + UP_PF     "; STRATA_GR_DOWN_RPW=1 STRATA_GR_UP_PF=1 bench-perf/hc_bench $T 40 80 $S/hc4_T${T}_a.bin | sed 's/ (best.*reads)//'
  cmp -s $S/hc4_T${T}_ref.bin $S/hc4_T${T}_a.bin || echo "   OUTPUTS DIFFER"
  printf "RPW1 + UP16      "; STRATA_GR_DOWN_RPW=1 STRATA_GR_UP16=1 bench-perf/hc_bench $T 40 80 $S/hc4_T${T}_b.bin | sed 's/ (best.*reads)//'
  cmp -s $S/hc4_T${T}_ref.bin $S/hc4_T${T}_b.bin || echo "   OUTPUTS DIFFER"
done
