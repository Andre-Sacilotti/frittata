#!/bin/bash
# llama.cpp as Unsloth's Qwen4 guide runs it (engram read from the SSD on demand, MTP with 2 drafts), 262K, q8_0 KV
export CUDA_DEVICE_ORDER=PCI_BUS_ID
M=<models>/Qwen4-35B-A3B-GGUF/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf
exec <llama.cpp-b13146>/llama-server --model "$M" \
  --load-mode mmap --lazy-mode on ${OT:-} \
  --spec-type ${SPEC:-draft-mtp} --spec-draft-n-max 2 \
  -c 262144 -ctk q8_0 -ctv q8_0 -np 1 --host 127.0.0.1 --port ${PORT:-18600} \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 "$@"
