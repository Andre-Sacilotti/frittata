#!/bin/bash
# hc_runs2.sh: the up kernel's prefetching variant (STRATA_GR_UP_PF) against the default, RPW 2, T = 1 2 4
cd /home/andre/strata/wt/strata-qwen4-perf
S=/tmp/claude-1000/-home-andre-strata/2555e29c-7226-496d-8a69-eaca1d30e78b/scratchpad
for T in 1 2 4; do
  for pf in 0 1; do
    printf "UP_PF=%s " $pf; STRATA_GR_DOWN_RPW=2 STRATA_GR_UP_PF=$pf bench-perf/hc_bench $T 40 80 $S/hcpf_T${T}_$pf.bin
  done
  cmp -s $S/hcpf_T${T}_0.bin $S/hcpf_T${T}_1.bin && echo "   outputs bitwise the default's" || echo "   OUTPUTS DIFFER"
done
