# Qwen4-35B-A3B on 3x Tesla V100 (q4_lite)

Qwen4-35B-A3B is the first public model on the `qwen4exp` architecture at the `q4_lite` shape.  The engine has the
shape (`-DSTRATA_GEOMETRY=q4_lite`); the published GGUF needs three conversions first.  This page is the recipe that
ran on 3x V100-PCIE-16GB (GPUs 1-3, 48 GiB total), CUDA 12.6, engine 0.1.73.

## 1. Build

```sh
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j 10
```

## 2. The trunk view and the pack

The published file is `block_count` 41 (40 trunk + the in-file MTP block `blk.40`) and uses llama.cpp's merged
tensors.  Write the 40-block trunk view, then pack it:

```sh
python terminal/tools/qwen4_split_gguf.py \
    --gguf Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    --out  qwen4-35b-a3b-trunk40.gguf

python terminal/tools/iq_pack.py \
    --gguf qwen4-35b-a3b-trunk40.gguf --out pack-trunk40 --compat-bf16
```

`qwen4_split_gguf.py` cuts `block_count`, `nextn_predict_layers`, `compress_ratios` and `recurrent_layers` to the
trunk and splits `attn_qkv_gate` / `ssm_beta_alpha` / `hc_*_down_inject` along the output dimension in llama.cpp's
order.  A quantized row is self-contained, so the parts are byte-exact slices of the source - Q8_0/Q5_K/Q4_K/IQ4_XS
bytes are not re-quantized.  The PLE/engram table (`per_layer_token_embd.weight`, 11.5 GB, IQ4_NL) stays in the
original shard 2 and is read with `--ple-gguf`.

## 3. Run

```JSON
{
 "exe": "build-q4lite/strata",
 "args": ["--pack", "pack-trunk40",
          "--native", "qwen4-35b-a3b-trunk40.gguf",
          "--native-dense-gguf", "qwen4-35b-a3b-trunk40.gguf",
          "--ple-gguf", "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
          "--expert-profile", "expert-profile.bin",
          "--expert-cache", "auto", "--prefill", "4096",
          "--max-context", "32768", "--kv", "fp16",
          "--spec", "2", "--vram-reserve-mib", "512"],
 "gpu": [1, 2, 3], "layer_split": "auto",
 "env": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "STRATA_NO_ARENA_THP": "1"}
}
```

`--native-dense-gguf` must name the trunk view: with only `--native` the engine adds the `--ple-gguf` file to the
dense list as well, and every tensor it holds twice is refused as a duplicate.  `--ple-gguf` is **shard 2** (the
file that holds `per_layer_token_embd.weight`), not shard 1.

The expert profile is a uniform 40 x 256 ranking (the pack's table; `tools/make_profile.py --no-base --n-layer 40 --n-expert 256`).

## 4. Measured

3x V100-PCIE-16GB, layer split 12/14/14 (0-11, 12-25, 26-39), `--kv fp16`, `--prefill 4096`, Q4_K_M.
`tools/strata_bench.py`, 2 runs, thinking off:

| Test | Result |
| --- | --- |
| chat decode (100 tokens) | 100.6-104.3 tok/s, first token 0.30-0.42 s |
| 4K prompt | 2,550-2,626 tok/s, first token 1.55-1.60 s |
| 16K prompt | 4,490-4,756 tok/s, first token 3.41-3.61 s |
| agent turn decode | 98.8 tok/s median, cache hit 70.7% |

Native context (`--max-context 1048576 --kv int8 --kv-resident 20480`): 1,048,576 cells live; a 1,035,830-token
prompt answered its needle correctly after reading 560,694 new tokens at 2,883 tok/s (475,136 reused), 110 tok/s
decode.  480,822-token prompt: 4,583 tok/s, 87 s.  94,518-token prompt: 6,327 tok/s, 15 s.  Pinned K/V for the full
context is 3.09 GiB.

Raw report: [2026-12-03-qwen4-35b-a3b-3x-v100](bench-results/2026-12-03-qwen4-35b-a3b-3x-v100/README.md).

## 5. Not yet

- **MTP drafting.** The published `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` sidecar is a 41-block `qwen4exp` file whose
  block uses `nextn.hc_head_down/up/norm`; the current runtime (`core/mtp.cpp`) is Flash-Next's `fc_*` layout.  The
  engine runs without it (`--spec 2` still gives lookup drafting; 2-5 drafts/check accepted on the probes above).
- **KV formats.** `--kv fp16|int8|q4_0|k8v4` are the existing ones; no bf16/fp8 storage on this path.

## 6. Multi-GPU and parallel slots (all measured)

Every run is `--kv int8`, thinking off, GPUs 1-3 (GPU 0 stays on the production NAMD job), stock `strata_bench.py`
suite unless marked "concurrency" (8 simultaneous 128-token requests through `/v1/chat/completions`).

### Default suite, one request at a time (c=1), 256K context

| Cards | chat decode | 4K prompt | 16K prompt | agent decode |
| --- | ---: | ---: | ---: | ---: |
| 2x V100 | 101.7 tok/s (TTFT 0.28 s) | 2,548 tok/s (1.61 s) | 4,083 tok/s (3.98 s) | 96.7 tok/s |
| 1x V100 | 77.8 tok/s | 2,498 tok/s | 2,606 tok/s | 81.0 tok/s |

Raw reports: [2x V100](bench-results/2026-12-03-qwen4-35b-a3b-2x-v100/README.md),
[1x V100](bench-results/2026-12-03-qwen4-35b-a3b-1x-v100/README.md).

### Parallel streams (3x V100)

| Config | Total KV | Per stream | Aggregate decode | Per stream |
| --- | ---: | ---: | ---: | ---: |
| 4 slots, 256K total | 262,144 | 65,536 | 166.6 tok/s | 47-72 tok/s |
| 8 slots, 256K total (mini) | 262,144 | 32,768 | 205.0 tok/s | 28-50 tok/s |
| 8 slots, 1M total | 1,048,576 | 131,072 | 200.2 tok/s | 24-51 tok/s |

The 8-slot 1M run keeps the K/V in 1.29 GiB of pinned RAM per slot (10.3 GiB total), the expert arena in
RAM, and lands at 10.2 / 11.5 / 13.1 GiB of the three cards' 16 GiB.  Two cards at the same 256K/8 slots:
218.5 tok/s aggregate, 13.9 / 14.5 GiB used.

## 7. 2M total KV across 8 streams (optimization pass)

Target: 8 slots x 262,144 cells = 2,097,152 total, int8 KV, KV pinned in RAM, prefill strong, decode good for
several users.  Config: `strata-qwen4-35b-a3b-2m-8s.json` (8 slots, `--kv int8 --kv-resident 20480
--prefill 2048 --no-prefill-borrow --vram-reserve-mib 256`, `STRATA_BATCH_DECODE_SHARE=2.0`, GPUs 1-3).

`--expert-cache auto` fits **all 10,240 profiled pairs** (3,072 + 3,584 + 3,584 slots, 5.31 / 6.34 / 7.11 GiB), so
no expert misses are left to buy with VRAM; the free 2.4-4.5 GiB per card is prompt-path headroom.  Cards sit at
11.5 / 12.8 / 13.6 GiB of 16.

### Long decode (512 new tokens each)

| Streams | Aggregate | Per stream |
| ---: | ---: | ---: |
| 4 | 145-181 tok/s | 62-75 tok/s (one outlier at 42) |
| 8 | 224-250 tok/s | 35-58 tok/s |

c=4 is the per-stream sweet spot (62-75 tok/s, the 50-60 target at 256K context); c=8 trades per-stream for
aggregate throughput.

### One reader + writers (45K-token prompt while 3 streams decode)

The reader runs at ~5,900 tok/s (7.5 s for 44.6K tokens) and the writers fall to 9-33 tok/s during it (aggregate
28-65 across runs).  This is compute contention, not expert-cache thrash: every expert is resident.  Tried and
measured, none fixed it: `--batch-groups 2` (worse solo), `--prefill 8192` (same prompt speed, worse solo),
`STRATA_BATCH_DECODE_SHARE=2.0` + `--no-prefill-borrow` (no gain here).  Interleaving decode inside a prefill
chunk is the next engine change, not a flag.

## 8. Production profile for 8 concurrent users

`strata-qwen4-35b-a3b-2m-8s.json`: 8 slots x 262,144 (2M total), `--kv int8 --kv-resident 65536`,
`--prefill 2048`, `--no-prefill-borrow`, `STRATA_BATCH_DECODE_SHARE=2.0`, `--vram-reserve-mib 256`, GPUs 1-3.
All 10,240 expert pairs resident; cards at 11.8 / 13.1 / 15.1 GiB of 16.

| Workload (512-token decodes) | Aggregate | Per stream |
| ---: | ---: | ---: |
| 4 streams | 136-176 tok/s | 51-81 tok/s |
| 8 streams | 232-266 tok/s | 38-54 tok/s |

### The known limit: one reader beside writers

A 45K-token prompt read beside 3 decoding streams still slows the writers to 9-33 tok/s (reader ~5,900-6,000
tok/s).  Not a cache problem: every expert is resident.  Measured and rejected: `--batch-groups 2` (solo decode
-25%), `--batch-groups 1` (reader 2,061 tok/s, writers 4.5), `--prefill 512`/8192, decode-share 4.0,
`STRATA_BATCH_YIELD_CHUNKS=1`, and a server-side decode-aware BYIELD (the pipelined read, which is what
`--batch-groups > 1` uses, never yields by design; the non-pipelined path is ~3x slower end to end).

The fix is engine-level continuous batching: split a prefill piece into sub-pieces and run a decode window
between them *inside the pipeline*, with a token budget per step (the SGLang/vLLM chunked-prefill model), not a
timer outside it.  No engine change for this is shipped here; the measurements above are the baseline for it.

## 9. MTP draft layer (the published sidecar)

The published `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` is a full `blk.40` + `nextn.*` block, not Flash-Next's `fc_*`
layout.  `tools/mtp_qwen4_rt.py` converts it into a drafter runtime without engine changes:

- `nextn.eh_proj` `[2N, N]` is split into `fc_embedding` (columns 0..N-1, applied to `enorm(e)`) and `fc_hidden`
  (columns N..2N-1, per hc stream): `eh_proj·[e;h] = E·e + H·h`, which is what the runtime already computes.
- `hc_attn_*` / `hc_ffn_*` become `attn_hyper_connection.*` / `mlp_hyper_connection.*`; the sidecar's fused
  `down_inject` `[hc_dim, hc_lr+hc]` is split into the down matrix and the 4-row inject.
- `nextn.hc_head_*` becomes `hyper_connection_mixer.*`; `ffn_*_shexp` becomes `mlp.shared_expert.*`; the 256 Q8_0
  gate/up/down experts are sliced into the native `[gate | up | down]` blob (0.86 GB).

Run: `python terminal/tools/mtp_qwen4_rt.py --gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp/rt`, then
`--mtp mtp/rt --spec 4`.  The drafter is 1.96 GB of VRAM; with `STRATA_MTP_STAGE0=1` it sits on the first card.

Measured (standard suite, c=1, 256K ctx, int8; MTP vs no MTP):

| Cards | chat decode | agent decode | 4K prompt | 16K prompt |
| --- | ---: | ---: | ---: | ---: |
| 2x V100 | 116.8 vs 101.7 tok/s (+15%) | 122.6 vs 96.7 (+27%) | 2,443 vs 2,548 | 3,794 vs 4,083 |
| 1x V100 | 82.7 vs 77.8 (+6%) | 102.5 vs 81.0 (+27%) | 2,406 vs 2,498 | 2,527 vs 2,606 |

Draft acceptance is 40.3% at `--spec 4` (129 drafts, 52 accepted in the smoke request).  Decode-heavy work wins;
long prompts pay a few percent for the verify windows.

Raw reports: [2x MTP](bench-results/2026-12-03-qwen4-35b-a3b-2x-v100-mtp/README.md),
[1x MTP](bench-results/2026-12-03-qwen4-35b-a3b-1x-v100-mtp/README.md).

## 10. Vision (picture reader) on the CPU, resident in RAM

Qwen4-35B-A3B ships `mmproj-BF16.gguf` (0.9 GB, `qwen3vl_merger`).  The reader that works with this model is the
0.2.25 own-tower `strata-vision` (no llama.cpp inside); the 0.1.59 `strata-vision` binary fails on the file's
`qwen4` tokenizer ("unknown pre-tokenizer type").  Build it from the source tree:

```sh
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision -j 8
```

Run it on the CPU and keep it resident (no VRAM, no unload between pictures):

```json
"vision": {
  "exe": "build-vision/bin/strata-vision",
  "mmproj": "mmproj-BF16.gguf",
  "model": "qwen4-35b-a3b-trunk40.gguf",
  "gpu": false, "max_tokens": 300, "threads": 28
}
```

The server adds `--vision` to the engine's arguments when the section is present.  Verified with a four-quadrant
image: "Top-left: Red / Top-right: Green / Bottom-left: Blue / Bottom-right: Yellow", 1.0 s for encode + answer,
reader at 916 MB RSS, `images: true` in `/health`.

### Concurrent read + decode (`STRATA_PIPED_CONCURRENT=1`)

The engine's reader-thread path (`generate.cpp:21161`, documented in BATCHING.md) decodes while a prompt is being
read.  It was not on in the earlier runs; with it on:

| Mixed workload | Writers before | Writers now | Reader now |
| --- | ---: | ---: | ---: |
| 3 writers + one 45K read | 9-33 tok/s | **29-47 tok/s** | 4,442 tok/s (was 5,900) |
| 7 writers + one 45K read | 7-14 tok/s | **22-38 tok/s** | 4,260 tok/s (was 5,900) |

Solo throughput does not regress; the 8-stream 512-token decode reaches **277.7 tok/s aggregate** (best measured),
4 streams 132 tok/s at 53-72 per stream.  The trade is the reader: it reads about 25% slower while the slots
decode.  This is the zero-engine-change answer to "one user reading must not stop the others"; the offline
chunked-prefill work (a decode window between chunks) is only needed if the remaining gap matters.

## 11. Mixed-workload matrix, split balance, and DFlash2

All on the 2M/8-stream config (8 x 256K, int8, KV pinned, MTP, vision, `STRATA_PIPED_CONCURRENT=1`).  Writers
decode a forced 600-token counting prompt (no early EOS); readers send a unique ~45K-token prompt.

| Writers + readers | Writer tok/s each | Reader prompt tok/s |
| --- | ---: | ---: |
| 8 + 0 | **51.7-54.1** (407-412 aggregate steady; 317 on the first run after a restart) | - |
| 7 + 1 | 34.2-37.0 | 3,166 |
| 6 + 2 | 32.4-32.8 | 4,156 / 4,405 |
| 5 + 3 | 34.0-34.4 | 4,210 / 4,446 / 5,188 |
| 4 + 4 | 41.0-41.5 | 4,133-5,201 |

The 8-writer run is the target: **52-54 tok/s per stream at 256K context** (407-412 tok/s aggregate; warm runs).  Readers cost the writers throughput
(they share the cards), but with `STRATA_PIPED_CONCURRENT=1` no writer falls below ~32 tok/s.

**Split balance.** `--layer-split 12,28` (16 layers on CUDA1, 12 on the head card CUDA2) measured 389.9 tok/s
aggregate, 50.4-53.9 per stream - slightly *worse* than the automatic split's steady 407-412.  `--batch-mtp` is
refused on a layer split ("the pipelined groups run no slot drafts") and measured 315.7.  Both stay off.

**DFlash2.** The RadixArk/Qwen4-35B-A3B-Dflash2 checkpoint (395M, 5 GQA layers, taps [19,23,27,31,35], width 8)
packs with the existing `tools/dflash2_pack.py`: 81 tensors, 539.4 MB, taps carried in the pack and read by
`df2.tap_layers()`.  Section 13 has the server keys, the corrected block-input tap and the engine geometry port
that still blocks it; the numbers above are raw decode, no slot drafting.

## 12. 16 x 128K profile (more users, same aggregate KV)

16 slots x 131,072 = 2,097,152 cells total, `--kv int8 --kv-resident 20480`, 16K answer cap, vision off.
The win over the first 16-slot attempt is the **split and the prefill chunk**, not new engine code:

- split **12,28** (CUDA1 layers 12-27, CUDA2 28-39 + head) instead of auto: every stage's expert cache now
  holds all of its pairs (4,096 / 3,072), 16 writers **477.4 tok/s aggregate, 30.6-33.4 per stream** (auto was
  435.9 / 28-30; `--batch-groups 4` was 413.0; prefill 4096 was 425.0; prefill 8192 + kv-resident 65536 was 162.3).
- prefill 2048 stays the best chunk at this slot count.

**Prefill (unique 32K prompts, 8 concurrent):** 5,464-5,817 tok/s per stream, **5,238 tok/s overall**.
**16 streams x ~45.7K-token prompts (64K-context profile):** **5,214 tok/s aggregate prefill**, then **39.4-46.4
tok/s decode per stream (one 88.3 outlier) = 751 tok/s aggregate decode** for 128-token answers.
A fixed prompt sent from 8 streams returns byte-identical answers (conversation-cache hits make its measured
prefill number meaningless, so only the equality is reported).

### 16-slot mix matrix (128K slots, split 12,28, prefill 2048)

Writers force 600-token decodes; readers send unique ~45K prompts. Per-stream figures are each request's own engine
timings.

| Writers + readers | Writer tok/s each | Reader tok/s each |
| --- | ---: | ---: |
| 16 + 0 | 30.6-33.4 | - |
| 15 + 1 | 28.9-33.6 | 4,051 |
| 14 + 2 | 23.5-34.5 | 3,849-3,994 |
| 8 + 8 | **35.1-35.9** | 5,180-6,120 |
| 4 + 12 | **78.2-80.1** | 5,852-6,296 |

The even mix is the best writer experience: eight readers prefilling serially while eight slots decode costs the
writers nothing (35+ tok/s each, above the all-decode 30.6-33.4), and every reader still reads at 5.2-6.1K tok/s.
Fewer writers buy much faster per-stream decode (4+12: 78-80 tok/s). This is the profile to optimize for.

## 13. DFlash2 through the server: a config-chosen pack, the Qwen4 tap, and what still blocks it

Since this section was first written the server takes a run config's own drafter (strata_control/drafting.py):
`"drafting": "dflash2"` with either `"draft_model": "<path>"` or
`"dflash2": {"pack": "<path>", "family": "qwen4", "tap": "block-input"}`.  Naming the pack lifts the
Qwen3.8-Flash-Next family gate for that config only; `pack_ready()` checks the exact file (a whole DF2P v1 pack:
magic, version, an index whose tensors lie inside the file, and its own size + SHA-256 kept in a `.ok` marker
beside it - there is no repository pin to compare a locally made pack with), and nothing is fetched or converted
for it.  The pinned Flash-Next flow is byte-identical when none of the keys is present.  `"tap": "block-input"`
adds the engine's `--draft-tap block-input`.

**The tap is the one thing that had to change in the engine.**  A pinned pack reads each target layer's completed
output, averaged over the hyper-connection streams (`df2_tap_gr`).  The Qwen4/RadixArk checkpoint (and SGLang's
DFLASH taps) was trained on the *next* layer's input instead: after the hyper-connection mix and per-stream
GemmaRMSNorm, immediately before attention, shape [tokens, 2048] - vLLM captures it at `layer + 1`
(`aux_hidden_state_layers`, qwen4_dflash2_taps.diff).  The CUDA/HIP verifier now has `--draft-tap output|block-input`
(core/tap_plan.hpp): the default keeps the measured Flash-Next tap exactly, and block-input takes that tensor from
the verifier's `mixed` buffer of layer `target + 1` and shifts the layer split's per-stage share and slot0 with it.
The Metal engine refuses the flag (its window writes output taps only).

**What blocked the Qwen4 drafter in Strata's engine (ported since: section 14):** `Dflash2Drafter::load` refuses the
pack's geometry outright - `NH_ != 32 || NKV_ != 8 || HD_ != 128 || rank_ != 256 || N_ != 2560` - and that is not a
conservative check: the attention kernel is written for 8 K/V heads x 4 query heads (32 queries) and the ring log's
activation row is 2560 bytes.  The Qwen4 pack is 16 heads / 2 K/V heads / hidden 2048.  Running it needs a second
kernel instantiation (64 queries per K/V head, a 2048-byte log row), a port, not a flag.  So a Qwen4 config now
reaches the engine with the right flags and fails there with the engine's own message until that port lands.

**The vLLM Qwen4 notes that do not apply to Strata:** the draft K/V is already a fixed ring (`kRing` 2064 slots per
layer, ~84 MB total, independent of the context; the "1520 MiB of draft head and buffers" in the old log is the
248320-row draft head, not K/V), so there is no full-sequence allocation to cap; the ring is the drafter's own and
has no attention-page divisibility constraint; and the selector reads exactly the rows it computed (`ndraft_`), so
there are no unfilled gathers to clamp.  The one measured opportunity left is QSA index sharing: Strata builds the
top-k per verify row, where vLLM's `index_share_for_mtp_iteration` reuses the anchor's blocks for the draft rows
(a speed/accuracy trade-off to measure, not a correctness fix).  Per-slot DFlash2 drafts on a layer split still
need serial windows (`--batch-groups 1`), where a draft-carrying window holds 8 rows: at 16 slots every row is a
slot's token, so nothing is left to draft with - the reason `--batch-mtp` reads the same there.

## 14. DFlash2 on Qwen4, ported and measured (2026-12-11, branch qwen4-df2)

**Port.** The drafter now takes any pack whose shape the kernels take (head dim 128, query heads a multiple of 4
per K/V head, rank 256, hidden a multiple of 512 up to 3072): the attention runs one block per group of 4 query
heads and finds the group's K/V head (Qwen4: 16 queries over 2 K/V heads, so 8 per K/V head; Flash-Next's 32 / 8
index exactly as before), and the dynamic-kernel row (4 x N / group), the attention partials and the ring log rows
(N codes, N / 32 scales) follow the pack.  Pack: `terminal/tools/dflash2_pack.py` on RadixArk/Qwen4-35B-A3B-Dflash2
@162f0a55 (Q8_0, 539 MB).  Parity against the torch port (`dflash2_parity`, 2300 context rows, past the 2048 window):
final rows cos >= 0.998, 7 of 7 tokens equal, 2.1 ms a round.

**Offline acceptance** (deterministic draft against a temperature-1 sample, top-p 0.95, top-k 20; tokens per round
walking the text, full vocabulary; 4 English prompts, thinking on, 1536 tokens each):

| block | code | refactor | explain | math | mean |
|---|---|---|---|---|---|
| 2 | 1.77 | 1.78 | 1.59 | 1.91 | 1.76 |
| 4 | 2.66 | 2.77 | 2.09 | 3.40 | 2.73 |
| 6 | 3.11 | 3.30 | 2.18 | 4.38 | 3.24 |
| 8 | 3.29 | 3.51 | 2.21 | 5.09 | 3.53 |

The enpt draft vocabulary costs about 0.1 at block 8.

**Served, one session, layer split 22 over 2 x RTX 3060 at 1500 MHz** (`--draft dflash2 --draft-tap block-input
--draft-fallback none --mtp-draft-vocab draft_vocab_enpt.bin`, parallel 1; 4 prompts x 2 seeds x 1024 tokens; tok/s
over all tokens):

| drafter | --spec | --draft-conf | tok/s | tokens/round | drafted/round | kept | ms/round |
|---|---|---|---|---|---|---|---|
| MTP rt-slim (production config) | 2 | - | 108.5 | 1.78 | 1.04 | 75% | 16.4 |
| DFlash2 | 6 | 0.35 | 115.6 | 2.64 | 2.50 | 66% | 22.9 |
| DFlash2 | 6 | 0.5 | **118.5** | 2.49 | 1.99 | 75% | 21.0 |
| DFlash2 | 8 | 0.2 | 100.5 | 2.82 | 3.55 | 51% | 28.1 |
| DFlash2 | 8 | 0.35 | 112.2 | 2.79 | 2.78 | 64% | 24.9 |
| DFlash2 | 8 | 0.5 | 116.2 | 2.57 | 2.13 | 74% | 22.1 |
| DFlash2 | 8 | 0.65 | 114.1 | 2.31 | 1.59 | 83% | 20.3 |
| DFlash2 | 8 | 0.8 | 111.7 | 2.10 | 1.23 | 90% | 18.8 |

Best: `--spec 6 --draft-conf 0.5`, +9% over the MTP (math 146, explain 97, about equal to the MTP on prose).

**Where a round goes** (`STRATA_DECODE_TIMING=1`, 16 requests): verify = 7.3 + 3.8 x T ms (T = window rows), the
DFlash2 draft 2.3 ms (MTP 0.8), commit 0.5.  The marginal verify row is the wall: 3.8 ms, while reading that row's
experts once (8 of 256 x 40 layers x 1.25 MB = 400 MB) takes about 1.1 ms at the card's 360 GB/s.  With today's
row cost even a drafter that is always right tops out near 180 tok/s at T 6, and the measured acceptance gives the
~118 above.  160 for one session needs the per-row verify cost about halved first (an nsys profile of T 4-6 windows
says which kernels grow with T; `bench-perf/run_arm.py --nsys` + `analyze_trace.py`).

**nsys, fixed windows** (`--draft-conf 0`, `--spec 2/4/6/8`, `--cuda-graph-trace=node`; `bench-perf/df2/prof*.sh`,
`prof_diff.py`): the verify graph's span per GPU, us (nsys inflates it a little):

| | T2 | T4 | T6 | T8 |
|---|---|---|---|---|
| GPU0 span | 6833 | 10080 | 14782 | 20160 |
| GPU1 span | 6843 | 9672 | 14934 | 20283 |
| GPU0 dense K-quant kernels | 1517 | 2137 | 8065 | 10032 |
| GPU1 dense K-quant kernels | 2540 | 3459 | 9544 | 12266 |
| GPU0 routed experts (gate/up + down) | 1803 | 3059 | 4179 | 5207 |

Up to 4 columns the dense K-quant matrices (shared expert, projections, head) run the qwen4-perf kernels
(`b6_warp_kernel`, `native_mmvq_il_pf_kernel`, `gr_up_q8_tc_pf_kernel`: `NCOLS <= 4`, `T <= 2..4`); at 5 and more
they fall back to `b6_mmvq_rows_kernel`, 4-5 times slower, so a row costs 3.0 ms (both GPUs) from T2 to T4 and 5 ms
past T4.  Extending those kernels to 8 columns would make T6 / T8 windows about 15-25% cheaper, worth an estimated
+5-8% for DFlash2 (~125 tok/s).  The routed experts grow ~1.1 ms a row over both GPUs, which is what reading a row's
400 MB of experts at the card's bandwidth costs: even with dense kernels that do not grow with T at all, one session
tops out near 150 tok/s on this layer split (the two cards take turns on every window).  160 needs both cards on every
window (expert or tensor parallel), not a better drafter.

**Not measured / not deployable as is:** DFlash2 runs here with one request slot; per-slot drafts on a layer split
need `--batch-groups 1` (serial windows), so the production 2-slot pipelined aggregate would be lost.  Scripts:
`bench-perf/df2/`.

## 15. One fast session: the qwen4-solo engine (2026-12-11, branch qwen4-solo)

Section 14's DFlash2 port, then the verify window made cheaper per row until one session passes 150 tok/s.  Every
change is opt-in (an environment switch, off by default), so the branch's binary serves the production configs
unchanged.  Measured on 2 x RTX 3060 12 GB at the 1500 MHz cap, layer split 22, one request slot, DFlash2 drafter,
the opencode sampling (temperature 1, top-p 0.95, top-k 20), 4 prompts x 1024 tokens, mean over runs:

| step | switch | tok/s |
|---|---|---|
| production MTP rt-slim (reference) | - | 108.5 |
| DFlash2 port (section 14), s6c50 | `--draft dflash2` | 121.2 |
| 5-8 column windows stay on the fast GEMVs | `STRATA_B6_WARP_WIDE=1`, `STRATA_MMVQ_IL_ROWS` 5-8 entries, `STRATA_MMVQ_IL_PF_WIDE` | 130.6 |
| INT8 tensor-core GEMV for Q5_K / Q8_0 windows (`tc8_mmvq.cu`) | `STRATA_TC8="13:512:4;13:0:3;14:0:2;8:8192:3;8:2048:4;8:512:3"` | 139.2 |
| Q6_K head on tc8, drafter GEMMs on tc8 | (`14:0:2` above), `STRATA_DF2_TC8=1` | 147.2 |
| async commit on the layer split | `STRATA_SPLIT_COMMIT_ASYNC=1` | 147.7 |
| router projection + top-k in one kernel | `STRATA_ROUTER_FUSED=1` | (verify -0.2 ms at T 3) |
| hyper-connection read: down projection on tc8 | `STRATA_HC_TC8DOWN=4` | 155.0 (28 runs) |
| ... with `--spec 8 --draft-conf 0.5` | | **159.3** (20 runs) |

Other spec settings with the final kernels: s6c35 157.2, s7c40 158.8 (8 runs each); run-to-run noise is +-3%
(the sampled text changes the acceptance: 2.4-2.7 tokens a round).  Long context (one request each, 768 tokens out):
a 53.9K-token code prompt 136.2 (MTP 113.1), a 39.9K-token document 159.7 (MTP 118.0); prefill unchanged (~2,480
tok/s on both).

**Verify cost** (`STRATA_DECODE_TIMING=1`, fit over the run's windows, `verify = a + b x T` ms): DFlash2 port
7.3 + 3.8 T; after the wide/tc8 GEMVs 9.80 + 2.19 T; after the HC read 10.07 + 1.74 T.  The drafter takes 1.8 ms a
round (2.1 before `STRATA_DF2_TC8`), the commit 0.02 ms (0.44 before the async commit).

**The pieces.**
- `tc8_mmvq.cu`: `mma.sync.m16n8k32.s8` with 16 weight rows as A and the whole window (2..8 tokens) as the n8 tile;
  the weights go straight from global memory into the A fragments.  Q5_K, Q6_K (the 248,320-row head: 1.27-1.32 ms
  at 1..8 columns), Q8_0.  The table `STRATA_TC8` names type:n_out:min_t.  Q8_0 matrices that the sm_86 defaults
  repack in place (`ssm_out`, `attn_output`) keep their own kernel.
- `router_fused.cu`: the BF16 router GEMV (8 rows a block, the warps split the reduction) and, in the last block to
  finish, the top-k with `redux.sync`; the same experts in the same order as `router_top10` on every bench row,
  weights within 3e-7; 21.3 -> 10.0 us at T 4.
- `fused_gr.cu` `STRATA_HC_TC8DOWN=4`: `hc_prep_kernel` normalises each (token, stream) and writes q8_1 blocks,
  `hc_down_tc8_kernel` runs the down + inject rows on tc8 in 4 K slices, the up kernels add the slices.  hc_bench,
  us a read at T 2/3/4/6/8: 28.5/33.8/44.7/61.8/90.6 -> 26.0/28.7/30.1/39.5/45.6.  T 1 keeps the exact kernels.
  `STRATA_HC_TC8_RES=1` adds a residual plane (error 250x smaller, 1-4 us slower a read).
- Async commit on two GPUs: each stage's next window follows its commit on the same stream; the first stage commits
  while the second GPU drafts.

**Quality.** Everything above is bitwise the default kernels except the HC read (8-bit activations into the down
projection).  Teacher-forced KL on 8 prompts x 256 tokens (`force_check.py score --path decode`, top-64 log-probs):
0.0057 against the default engine; the default against itself 0.00004 with the same windows, but 0.0043-0.0047 with
only the window composition changed (`--draft-conf 0.45`, `--spec 4`), and the residual variant, numerically 250x
closer, 0.0060.  So the read's own loss sits under the engine's window-composition noise (some T-dependent kernels
are not bitwise the same across window sizes).

**Where a T 4 window goes now** (nsys, node trace, per window): GPU0 kernels 10.1 ms, GPU1 11.1 ms including the
1.7 ms drafter; routed experts (`native_gu_fused` + `native_down_lds`) 4.5 ms, Q5_K projections on tc8 2.5 ms,
the HC reads 2.4 ms, the head 1.3 ms.  The two cards still take turns on every window (layer split, no P2P).

**Run it:** the env of `bench-perf/df2`-style test configs above plus `STRATA_ROUTER_FUSED=1 STRATA_HC_TC8DOWN=4
STRATA_SPLIT_COMMIT_ASYNC=1 STRATA_DF2_TC8=1`, `--draft dflash2 --draft-tap block-input --draft-fallback none
--spec 8 --draft-conf 0.5`, parallel 1.  Not measured: more than one slot (per-slot drafts on a layer split need
serial windows, section 14).
