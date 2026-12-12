#!/bin/bash
cd /home/andre/strata/wt/strata-qwen4-solo
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=build-solo/bench/tc8_bench
for shp in "q5k 2048 8192 8" "q5k 2048 4096 8" "q5k 2048 512 8" "q5k 512 2048 1" "q5k 512 2048 2"; do
  set -- $shp
  for T in 1 2 3 4 8; do $B $1 $2 $3 $T 40 20 $4; done
done
for shp in "q8_0 2048 8192" "q8_0 4096 2048" "q8_0 2048 512"; do
  set -- $shp
  for T in 2 8; do for kw in 2 4 8; do for u in 2 4; do $B $1 $2 $3 $T 40 20 $kw $u; done; done; done
done
