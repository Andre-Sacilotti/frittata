#!/bin/bash
# $1 = url, $2 = name, $3 = phases (default 123).  Long-context phases on one engine start.
cd /home/andre/strata/wt/strata-qwen4-opt
P=${3:-123}
if [[ $P == *1* ]]; then echo "## phase 1: one client, ~180K prompt"
python3 bench-opt/load.py "$1" --clients 1 --rounds 1 --max-tokens 512 --long 180000 --json bench-opt/results/$2.long1.json; fi
if [[ $P == *2* ]]; then echo "## phase 2: one ~180K prompt + one short (starts 2 s later), together"
python3 bench-opt/load.py "$1" --clients 2 --rounds 1 --max-tokens 1536 --long 180000 --long-clients 0 --json bench-opt/results/$2.long2.json; fi
if [[ $P == *3* ]]; then echo "## phase 3: two ~110K prompts together"
python3 bench-opt/load.py "$1" --clients 2 --rounds 1 --max-tokens 512 --long 110000 --json bench-opt/results/$2.long3.json; fi
