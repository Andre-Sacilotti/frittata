#!/usr/bin/env bash
# FRITTATA: download the model files at pinned revisions, check their sha256, and make the engine's files from them.
#
#   frittata/prepare.sh MODELS_DIR
#
# Needs: curl, sha256sum, python3 with numpy. About 28 GB of downloads and 16 GB of converted files; shard 1 of the
# GGUF is only read to make the trunk view, so it can be deleted afterwards. Every step is skipped when its output
# already exists, and an interrupted download continues where it stopped.
set -euo pipefail
M=${1:?usage: frittata/prepare.sh MODELS_DIR}
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python3}
mkdir -p "$M"
M=$(cd "$M" && pwd)

get() {  # repo revision file sha256 dest
  local url="https://huggingface.co/$1/resolve/$2/$3"
  mkdir -p "$(dirname "$5")"
  if [[ ! -f $5 ]] || ! echo "$4  $5" | sha256sum -c --status; then
    echo "downloading $1/$3"
    curl -L --fail --retry 5 -C - -o "$5.part" "$url"
    mv "$5.part" "$5"
    echo "$4  $5" | sha256sum -c || { echo "sha256 mismatch: $5"; exit 1; }
  fi
}

UNSLOTH=85a51187d937d87d799be9a10fa30732ee31432c
DF2=162f0a55c9d0649a91eaf7d4514df15f6c5c95c8
Q=$M/Qwen4-35B-A3B-GGUF
D=$M/Qwen4-35B-A3B-Dflash2

# 1. Unsloth's UD-Q2_K_XL (shard 1: the model; shard 2: the per-layer embedding table, read from the SSD at run time)
get unsloth/Qwen4-35B-A3B-GGUF $UNSLOTH UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf \
    3f2281d1735242bfc7d44d28f151e54a3b3d963c2796b320a2621eca7ef0f75a "$Q/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"
get unsloth/Qwen4-35B-A3B-GGUF $UNSLOTH UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf \
    419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 "$Q/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf"

# 2. RadixArk's DFlash2 drafter for Qwen4-35B-A3B
get RadixArk/Qwen4-35B-A3B-Dflash2 $DF2 model.safetensors \
    50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d "$D/model.safetensors"
get RadixArk/Qwen4-35B-A3B-Dflash2 $DF2 config.json \
    62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f "$D/config.json"

# 3. The trunk view (the 40 decoder layers without the MTP block) and Strata's pack of it (dense weights, tokenizer)
cd "$REPO"
[[ -f $Q/qwen4-35b-a3b-trunk40-q2.gguf ]] || "$PY" terminal/tools/qwen4_split_gguf.py \
    --gguf "$Q/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf" --out "$Q/qwen4-35b-a3b-trunk40-q2.gguf"
[[ -f $Q/pack-trunk40-q2/dense.bin ]] || "$PY" terminal/tools/iq_pack.py \
    --gguf "$Q/qwen4-35b-a3b-trunk40-q2.gguf" --out "$Q/pack-trunk40-q2" --compat-bf16

# 4. The DFlash2 drafter in the engine's format (Q8_0, 539 MB; sha256 f168caf3e376...)
mkdir -p "$D/pack"
[[ -f $D/pack/qwen4-df2-q8.pack ]] || "$PY" terminal/tools/dflash2_pack.py \
    "$D/model.safetensors" "$D/config.json" "$D/pack/qwen4-df2-q8.pack"

# 5. The expert order file every run here used
cp -n frittata/data/expert-profile-qwen4.bin "$Q/expert-profile-qwen4.bin"

echo "ready: now  python3 frittata/make_config.py --models $M --out frittata.json"
