#!/bin/bash
S=/tmp/claude-1000/s/294722349171/scratchpad/df2
for t in ${TAGS:-s8c35 s8c20 s8c50}; do
  CFG=$S/df2-$t.json TAG=$t PARITY=0 $S/serve_test.sh
  grep -E "capped|--spec [0-9]|draft-conf" $S/serve-engine.log | grep -o -E "capped[^;]*|--spec [0-9]+ --draft-conf [0-9.]+" | sort -u
done
