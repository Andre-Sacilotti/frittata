#!/bin/bash
# $1 = url, $2 = name.  Short decode check, then the long phases 1 and 2.
cd /home/andre/strata/wt/strata-qwen4-opt
echo "## phase A: short prompts, 1 and 2 clients"
python3 bench-opt/load.py "$1" --clients 1,2 --rounds 3 --max-tokens 512 --json bench-opt/results/$2.sampled.json | tail -3
bench-opt/long_seq.sh "$1" "$2" 12
