#!/bin/bash
# max SM clock per GPU while a command runs: clockwatch.sh OUT -- cmd...
OUT=$1; shift; shift
( m0=0; m1=0; while true; do read a b < <(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | tr '\n' ' ');
  (( a > m0 )) && m0=$a; (( b > m1 )) && m1=$b; echo "$m0 $m1" > $OUT; sleep 0.5; done ) &
W=$!
"$@"; rc=$?
kill $W; echo "max SM clock during the run: $(cat $OUT)"; exit $rc
