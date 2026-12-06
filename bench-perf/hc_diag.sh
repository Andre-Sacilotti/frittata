#!/bin/bash
cd /home/andre/strata/wt/strata-qwen4-perf
S=/tmp/claude-1000/-home-andre-strata/2555e29c-7226-496d-8a69-eaca1d30e78b/scratchpad
for T in 1 2 4; do
  STRATA_GR_DOWN_RPW=4 bench-perf/hc_bench $T 40 3 $S/hcd_T${T}_ref.bin > /dev/null
  printf "RPW1 PF  "; STRATA_GR_DOWN_RPW=1 STRATA_GR_UP_PF=1 bench-perf/hc_bench $T 40 80 | sed 's/ (best.*reads)//'
  printf "V5=2 pm  "; STRATA_GR_DOWN_V5=2 STRATA_GR_UP_PF=1 bench-perf/hc_bench $T 40 80 $S/hcd_T${T}_x.bin | sed 's/ (best.*reads)//'
  cmp -s $S/hcd_T${T}_ref.bin $S/hcd_T${T}_x.bin && echo "   bitwise the default's" || echo "   OUTPUTS DIFFER"
  printf "diag 3   "; STRATA_GR_DOWN_V5=2 STRATA_GR_DIAG=3 STRATA_GR_UP_PF=1 bench-perf/hc_bench $T 40 80 | sed 's/ (best.*reads)//'
  printf "diag 9   "; STRATA_GR_DIAG=9 STRATA_GR_UP_PF=1 bench-perf/hc_bench $T 40 80 | sed 's/ (best.*reads)//'
done
