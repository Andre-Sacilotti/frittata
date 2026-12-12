#!/bin/bash
# the interleaved kernels at 5..8 columns against today's b6 rows kernel, and the production path at 2..4 for scale
cd /home/andre/strata/wt/strata-qwen4-solo
S=/tmp/claude-1000/s/294722349171/scratchpad/df2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 STRATA_B6_MMVQ_ROWS=1 STRATA_B6_WARP=4
B=build-solo/bench/gemv_bench
PROD_ROWS="13:2:0,0,2,2,2;13:3:0,0,2,2,2;13:4:0,0,2,2,2"
run() {
  local label=$1 ty=$2 ni=$3 no=$4 T=$5 L=$6 mode=$7; shift 7
  local out=$S/gv_x.bin; [[ $mode == ref ]] && out=$S/gv_ref.bin
  printf "%-14s " "$label"; env "$@" $B $ty $ni $no $T $L 20 $out 2>&1 | tr -d '\n'
  if [[ $mode == cmp ]]; then cmp -s $S/gv_ref.bin $S/gv_x.bin && echo "  same" || echo "  OUTPUTS DIFFER"; else echo "  (ref)"; fi
}
for shp in "q5k 13 2048 8192 40" "q5k 13 2048 4096 40" "q5k 13 2048 512 40" "q5k 13 512 2048 40" "q6k 14 2048 248320 3"; do
  set -- $shp; ty=$1 tid=$2 ni=$3 no=$4 L=$5
  for T in 2 3 4; do
    echo "== $ty $ni -> $no T=$T (production path)"
    run "prod" ${ty}_il $ni $no $T $L ref STRATA_MMVQ_IL_PF=3 STRATA_MMVQ_IL_ROWS="$PROD_ROWS"
  done
  for T in 5 6 8; do
    echo "== $ty $ni -> $no T=$T"
    run "b6 rows" $ty $ni $no $T $L ref
    run "b6 warp rw2" $ty $ni $no $T $L cmp STRATA_B6_WARP_WIDE=1
    for pf in 0 3; do for r in 1 2; do
      run "il pf$pf r$r" ${ty}_il $ni $no $T $L cmp STRATA_MMVQ_IL_PF=$pf STRATA_MMVQ_IL_ROWS="$tid:$T:$r,$r,$r,$r,$r"
    done; done
  done
done
