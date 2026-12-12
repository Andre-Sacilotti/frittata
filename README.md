# FRITTATA

**An overly optimized Qwen4-35B-A3B engine for two RTX 3060s.**

FRITTATA is a fork of [Strata](https://github.com/Niko1221/Strata) (MIT), taken at commit `ac85058ca` (2026-12-04)
and tuned for one setup only:

- the model: Qwen4-35B-A3B, Unsloth's `UD-Q2_K_XL` GGUF;
- the hardware: two 12 GB RTX 3060s, with no P2P link between them and the GPU clock capped at 1500 MHz;
- the workload: one chat session at a time, with 262,144 tokens of context.

Everything that is not on that path is Strata as it was on 2026-12-04. Strata's own README is kept as
[README.strata.md](README.strata.md).

On this machine FRITTATA decodes **151 tok/s on average across five kinds of text** (median of the runs: 156):
about 159-168 on code, 210 on math and 105-115 on prose. That is **1.6× upstream Strata, 2.3× llama.cpp and 2.8×
Project Maya** on the same model file and context. On long prompts it decodes 109-134 tok/s at 38K-127K tokens of
context. It reads prompts at about 3,250 tok/s, with the prompt path of upstream Strata as of 2026-12-09. The output
stays as close to llama.cpp's as the other engines' do: KL 0.0057.

## Results

All engines below ran the same model files on the same machine (see [Hardware](#hardware)), each with
**one session, 262,144 tokens of context and 8-bit KV cache**. The harness was the same for every engine, and so
were the prompts and the sampling settings. [How it was measured](#how-it-was-measured) gives the details, and
[the engines compared](#the-engines-compared) gives the exact versions and options.

### Decode speed by text type

Tokens per second while generating, one session, 1024 tokens out, thinking on. Each cell is **mean / median** of
5 runs, and "all" covers the 25 runs.

| engine | code | refactor | explain | math | essay | all |
|---|---:|---:|---:|---:|---:|---:|
| **FRITTATA** | **159.0 / 156.0** | **168.1 / 170.8** | **114.8 / 115.7** | **209.7 / 214.4** | **104.9 / 104.7** | **151.3 / 155.5** |
| Strata 04/12 + `qwen4-perf` (FRITTATA's base) | 120.3 / 120.2 | 122.0 / 120.5 | 108.3 / 108.2 | 127.4 / 127.3 | 104.5 / 104.3 | 116.5 / 119.3 |
| Strata upstream, MTP (its default) | 96.9 / 96.5 | 99.5 / 100.8 | 86.8 / 86.8 | 105.5 / 105.2 | 84.8 / 84.7 | 94.7 / 95.6 |
| Strata upstream, DFlash2 | 98.4 / 100.4 | 100.8 / 100.6 | 82.5 / 82.8 | 115.5 / 115.0 | 78.4 / 79.2 | 95.1 / 96.0 |
| llama.cpp (Unsloth build), MTP | 70.9 / 71.0 | 70.4 / 69.9 | 59.9 / 60.3 | 77.0 / 76.8 | 56.6 / 57.0 | 67.0 / 69.1 |
| Project Maya, MTP | 55.9 / 55.8 | 56.9 / 57.2 | 51.8 / 52.6 | 57.0 / 58.2 | 50.9 / 51.2 | 54.5 / 53.7 |

Drafters predict code and math well, so FRITTATA's large drafter windows pay off most there. On prose they are right
less often. On essays FRITTATA ties its base engine, which uses the smaller MTP drafter.

### Long prompts: prefill and decode

Three long prompts, 256 tokens out, each run 3 times with a fresh random first line, so nothing is cached:

- **code**: 54,190 tokens of CUDA source;
- **docs**: 38,134 tokens of English documentation;
- **mixed**: 127,091 tokens of both.

Each cell is **mean / median** of the 3 runs.

Prefill (prompt tokens / time to first token), tok/s:

| engine | code, 54K | docs, 38K | mixed, 127K |
|---|---:|---:|---:|
| FRITTATA | 3250 / 3254 | 3241 / 3249 | 3242 / 3242 |
| Strata 04/12 + `qwen4-perf` | 2443 / 2451 | 2379 / 2373 | 2467 / 2460 |
| Strata upstream, MTP | 3235 / 3244 | 3009 / 2977 | 3263 / 3287 |
| Strata upstream, DFlash2 | **3430 / 3385** | **3291 / 3292** | **3329 / 3322** |
| llama.cpp (Unsloth build) | 811 / 800 | 808 / 794 | 783 / 771 |
| Project Maya | 1346 / 1363 | 1274 / 1293 | 1321 / 1334 |

Decode after the long prompt, tok/s:

| engine | code, 54K | docs, 38K | mixed, 127K |
|---|---:|---:|---:|
| **FRITTATA** | **119.5 / 122.3** | **134.1 / 129.6** | **108.9 / 109.8** |
| Strata 04/12 + `qwen4-perf` | 106.0 / 105.1 | 116.7 / 118.1 | 101.0 / 103.3 |
| Strata upstream, MTP | 88.1 / 88.2 | 93.9 / 94.2 | 82.8 / 88.1 |
| Strata upstream, DFlash2 | 87.1 / 83.5 | 89.8 / 86.5 | 77.7 / 78.1 |
| llama.cpp (Unsloth build) | 61.6 / 62.1 | 67.7 / 67.7 | 57.2 / 56.5 |
| Project Maya | 55.7 / 55.7 | 58.3 / 57.6 | 53.0 / 53.1 |

FRITTATA reads prompts with upstream Strata's prompt path as of 2026-12-09 (item 4 of
[What was changed](#what-was-changed)), so its prefill falls between upstream's two runs. Upstream's DFlash2 run is
still 2-5% faster, and the difference comes with placement: in a shorter probe, upstream's own binary with
FRITTATA's placement (all experts resident, layers split 22 / 18) read these prompts at 3,056-3,219 tok/s.

### Quality: KL divergence

KL divergence measures how far each engine's next-token probabilities are from a reference. Here it is computed
on 2,048 forced tokens (8 prompts × 256: code, explain, math and refactor), against llama.cpp running the same
`UD-Q2_K_XL` file, and over the reference's top-20 tokens. Lower is closer. "Top-1" is the share of positions where
the engine and llama.cpp rank the same token first.

| engine | KL, mean | KL, median of the 8 prompts | top-1 | KL by kind: code / explain / math / refactor |
|---|---:|---:|---:|---|
| **FRITTATA** | **0.0057** | 0.0042 | 98.1% | 0.0047 / 0.0122 / 0.0019 / 0.0040 |
| Strata 04/12 + `qwen4-perf` | 0.0073 | 0.0042 | 97.6% | 0.0040 / 0.0183 / 0.0025 / 0.0042 |
| Strata upstream, MTP | 0.0060 | 0.0042 | 98.1% | 0.0042 / 0.0139 / 0.0019 / 0.0042 |
| Strata upstream, DFlash2 | 0.0063 | 0.0042 | 97.8% | 0.0047 / 0.0148 / 0.0017 / 0.0042 |
| Project Maya | 0.0074 | 0.0048 | 97.3% | 0.0051 / 0.0171 / 0.0024 / 0.0048 |
| llama.cpp (reference) | 0 | 0 | 100% | |

How to read it:

- **These are differences between engines on the same quantized weights, not quality against the original model.**
  Every engine reads the same `UD-Q2_K_XL` file, so this table shows whether an engine computes it faithfully. It
  does not say how much the quantization costs.
- **Differences below about 0.005 are noise.** Strata upstream with MTP and with DFlash2 run the same arithmetic,
  only with different draft windows, and they differ by KL 0.0047 from each other. Some kernels depend on the window
  size, so they are not bitwise the same across windows.
- **Explanations score highest everywhere.** Long prose has more near-ties between candidate tokens.

FRITTATA's one lossy change, the 8-bit hyper-connection read, does not move it outside that band.

**Long prompts.** The prompts above are short, so the decode path reads nearly all of them. To check the prompt path,
the same test ran on two long prompts, 15,734 tokens of code and 18,112 of docs, each followed by 256 forced tokens
(`frittata/bench/kl/set-long.json`, 512 positions):

| engine | KL, mean | top-1 | KL: code / docs |
|---|---:|---:|---|
| FRITTATA | 0.0059 | 98.4% | 0.0087 / 0.0030 |
| FRITTATA with the 04/12 prompt path | 0.0058 | 98.8% | 0.0091 / 0.0026 |

The two prompt paths leave the model in the same state, within noise.

## Hardware

| | |
|---|---|
| GPUs | 2× NVIDIA GeForce RTX 3060 12 GB (sm_86), 170 W power limit, **no P2P**: the two cards exchange data through host memory (~11 GB/s per card with pinned memory) |
| GPU clock | **capped at 1500 MHz** (SM clock; the card's rated boost is 1777 MHz). The cap is deliberate: on this machine it saved ~35% of the energy for ~8% of decode speed. Every number in this README was measured with it, and the harness logged the highest clock of every run |
| CPU | Intel Xeon E5-2680 v4, 14 cores / 28 threads (2016) |
| RAM | 31 GB DDR4 |
| Disk | NVMe SSD in a PCIe 2.0 x4 slot (~1.45 GB/s reads). The model's 11.5 GB per-layer embedding table is read from it while decoding |
| Software | Ubuntu 22.04, NVIDIA driver 580.196.07, CUDA 12.2 |

### Where the model lives

| | |
|---|---|
| Weights | 16.2 GB `UD-Q2_K_XL` main file, with every expert resident in VRAM. The layers are split 22 / 18 across the two cards |
| Per-layer embeddings | the 11.5 GB second shard (Qwen4's per-layer token table) stays on the SSD. The rows each token needs are read from it, ahead of the layer that uses them |
| KV cache | **int8**. The most recent 32,768 positions are in VRAM; older ones move to pinned host RAM. Context is **262,144 tokens** |
| Conversation cache | 3,800 MiB of pinned RAM keeps the last conversation's state, so a follow-up message does not re-read the whole prompt |
| Drafter | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), a 790 MB drafter that proposes a block of tokens in one pass, packed to Q8_0 (539 MB). It proposes up to 8 tokens a round, and drafts are cut where its confidence falls below 0.5 |

## What was changed

FRITTATA is Strata plus four sets of changes. The first three are in the CUDA engine, all for decode with one
session, and each new kernel path sits behind an environment switch that is off by default. The fourth brings in
upstream Strata's newer prompt path. With the switches off, decode is Strata's 04/12 Qwen4 engine with the fixes
listed under "Smaller changes" below, and prompts are read as upstream Strata read them on 2026-12-09.

**1. Decode kernels for small windows (2026-12-06, `qwen4-perf`).** With speculative decoding, each round verifies a
few tokens at once (a "window" of T = 2-4 tokens). The stock kernels were tuned for T = 1 or for large prompts, so
this set adds:

- warp-per-row K-quant GEMVs for 2-4 columns, with interleaved prefetch;
- a fused gate/up Q8 path on tensor cores;
- per-layer embedding rows fetched off the kernel-launch path (pipelined groups);
- a faster router.

The branch also added two pipelined request slots, which FRITTATA's one-session profile does not use. Details:
[docs/QWEN4_35B.md](docs/QWEN4_35B.md), bench scripts in `bench-perf/` and `bench-opt/`.

**2. DFlash2 for Qwen4 (2026-12-11).** The engine's DFlash2 drafter kernels were written for another model. They now
accept any drafter shape the kernels support, including RadixArk's Qwen4 drafter: 16 query heads over 2 KV heads,
hidden size 2048. Parity against the reference PyTorch port: cosine ≥ 0.998 on the final rows. With the MTP drafter,
one session decoded 108.5 tok/s; with DFlash2, 118.5.
[docs/QWEN4_35B.md §14](docs/QWEN4_35B.md#14-dflash2-on-qwen4-ported-and-measured-2026-12-11-branch-qwen4-df2).

**3. The one-session engine (2026-12-11, `qwen4-solo`).** DFlash2 works best with windows of 6-8 tokens, but past 4
columns the dense kernels fell back to a path 4-5× slower. This set makes each extra token in a window cheaper.
Measured with the development harness in `bench-perf/`: 4 prompts (code, refactor, explain, math; no essay) × 1024
tokens, so the numbers run higher than the five-kind mean in [Results](#results):

| step | switch | tok/s |
|---|---|---:|
| Strata 04/12 + `qwen4-perf`, MTP drafter (reference) | - | 108.5 |
| DFlash2 port | `--draft dflash2` | 121.2 |
| the fast GEMVs extended to 5-8 column windows | `STRATA_B6_WARP_WIDE`, `STRATA_MMVQ_IL_ROWS`, `STRATA_MMVQ_IL_PF_WIDE` | 130.6 |
| INT8 tensor-core GEMV for Q5_K / Q6_K / Q8_0 windows (`mma.sync.m16n8k32.s8`, `tc8_mmvq.cu`) | `STRATA_TC8` | 139.2 |
| the 248K-row Q6_K output head and the drafter's GEMMs on the INT8 tensor cores | `STRATA_DF2_TC8` | 147.2 |
| commit on the layer split made asynchronous (GPU 0 commits while GPU 1 drafts) | `STRATA_SPLIT_COMMIT_ASYNC` | 147.7 |
| router GEMV and top-k fused into one kernel (`router_fused.cu`) | `STRATA_ROUTER_FUSED` | (−0.2 ms a window) |
| hyper-connection read: down projection on INT8 tensor cores (the one lossy change) | `STRATA_HC_TC8DOWN=4` | 155.0 |
| drafter window 8, confidence 0.5 | `--spec 8 --draft-conf 0.5` | **159.3** |

Cost of verifying a window of T tokens, in ms:

| | fixed cost | per extra token |
|---|---:|---:|
| before | 7.3 | 3.8 |
| after | 10.1 | 1.74 |

Every change is bitwise identical to the stock kernels except the hyper-connection read, which feeds 8-bit
activations into one projection. Its loss is smaller than the noise between window sizes; the KL table above shows
the engine as a whole. Write-up: [docs/QWEN4_35B.md §15](docs/QWEN4_35B.md#15-one-fast-session-the-qwen4-solo-engine-2026-12-11-branch-qwen4-solo).

**4. Upstream Strata's prompt path (2026-12-12).** Upstream kept improving prefill after the fork: 68 commits up
to `7db5058` (2026-12-09). Among them are a fused MoE combine with the hyper-connection write, a tensor-core GDN
scan, one launch to route all 256 experts and a prefill region sized per card. None of FRITTATA's decode changes
touched the prompt-path sources, so `engine/src/prefill/` and `engine/include/strata/prefill/` were taken whole from
upstream. Outside them, the new code needed three things:

- nine headers, as upstream has them. The Q4S expert format, the looped adapter and the FP8 KV cache they describe
  stay compiled out of this build;
- `SessionState::flush_gdn_deferred_layer`, a no-op here: FRITTATA keeps no deferred GDN state to flush;
- the entry points of upstream's AVX-512 int8 CPU expert path, which FRITTATA does not carry. They answer
  "not supported" (`engine/src/kernels/cpu/frittata_i8_cpu_stubs.cpp`), so the prompt path never takes that branch.
  All experts are in VRAM anyway.

Same harness and runs as [Results](#results):

| | 04/12 prompt path | 09/12 prompt path |
|---|---:|---:|
| prefill, 38K-127K tokens, tok/s (mean of 9 runs) | 2,438 | **3,244** |
| decode, short prompts, tok/s (mean / median of 25 runs) | 146.8 / 150.0 | 151.3 / 155.5 |
| decode after a long prompt, tok/s (mean of 9 runs) | 124.4 | 120.8 |
| drafted tokens accepted after a long prompt | 70.4% | 68.5% |
| KL against llama.cpp, short / long prompts | 0.0059 / 0.0058 | 0.0057 / 0.0059 |

Decode runs the same kernels before and after. With `STRATA_DECODE_TIMING=1`, the time of a decode window (verify,
draft and commit) of T tokens fits 12.03 + 1.74·T ms before and 12.07 + 1.72·T after on short prompts, and
12.31 + 2.07·T against 12.40 + 2.04·T after a long prompt. The decode differences in the table follow the drafter's
hit rate, which depends on the sampled text. Raw results: the `frittata-0412-prefill` files in
`frittata/bench/results/`.

**Smaller changes:**

- a build fix for sm_86 (`DotG` for non-split formats);
- Qwen4 effort levels and `preserve_thinking` in the server;
- the tool-call template's `items` filter;
- an English + Portuguese draft vocabulary (`terminal/data/draft_vocab_enpt.bin`);
- `terminal/tools/force_check.py` takes `FC_TOPK` to save more log-probabilities per position.

The full list is `git log ac85058ca..main`.

## How to run

Requirements:

- Linux;
- 2 NVIDIA GPUs with 12 GB each, sm_86 (other cards build, but the kernel tables were tuned on this one);
- CUDA 12.x, CMake and Ninja;
- 32 GB RAM;
- about 45 GB of disk;
- Python 3.10+ with `numpy` (conversion tools only; the server uses the standard library alone).

**1. Build the engine.**

```bash
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=OFF \
      -DCMAKE_CUDA_ARCHITECTURES=86
ninja -C build strata
```

**2. Get the models and convert them.** The script downloads at pinned revisions and checks every sha256:

- Unsloth's `UD-Q2_K_XL`, both shards, 27.7 GB;
- RadixArk's DFlash2 drafter, 0.8 GB.

It then makes the files the engine reads:

- the 40-layer trunk view of the GGUF, 15.7 GB;
- Strata's pack of it (dense weights and tokenizer);
- the Q8_0 drafter pack.

Shard 1 is only read during this step, so you can delete it afterwards.

```bash
frittata/prepare.sh ~/models
```

**3. Write the run config and start the server.**

```bash
python3 frittata/make_config.py --models ~/models --out frittata.json
python3 terminal/serve/server.py --engine strata --config frittata.json \
        --host 127.0.0.1 --port 18121 --no-api-key --fit-max-tokens
```

The server speaks the OpenAI API (`/v1/chat/completions`, streaming, tools) and the Anthropic API (`/v1/messages`)
at `http://127.0.0.1:18121/v1`. Thinking is on by default; `reasoning_effort` sets the level. Use the model card's
sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0 for thinking mode.

To change the setup, use the options of `make_config.py`:

- `--context` for the context size;
- `--kv-resident` for how many KV positions stay in VRAM;
- `--layer-split` for the decoder layers on GPU 0.

The `STRATA_*` switches in the config are the measured profile: remove one to turn its change off.

## How it was measured

Speed: `frittata/bench/bench.py`.

- **Requests.** Every engine got the same requests on its OpenAI-compatible `/v1/chat/completions`, streamed.
- **Sampling.** The model card's thinking-mode settings: temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence
  penalty 0. Seeds were fixed, and thinking was left at its default (on).
- **Decode.** `(completion tokens − 1) / (last token time − first token time)`, timed on the client, so the server's
  own timers are not used. Reasoning tokens count, since they are decoded like any other.
- **Prefill.** `prompt tokens / time to first token`.
- **Short prompts.** Five kinds (`frittata/bench/prompts.json`): code (write a log parser and tests), refactor,
  explain (write-ahead logging), math (a word problem) and essay. Each ran 5 times, with different seeds and 1024
  tokens out.
- **Long prompts.** Three, each ending with a question, each run 3 times with 256 tokens out:
  - `long_code`: CUDA source from this repo, ~54K tokens;
  - `long_doc`: Strata's English docs, ~38K tokens;
  - `long_mix`: both, ~127K tokens.

  Each run starts with a random line, so no engine can reuse a cached prefix.
- **Reported.** Every speed cell is *mean / median* of its runs. At temperature 1 the sampled text, and with it the
  drafter's hit rate, changes from run to run, so single runs of one engine can differ by several percent.
- **Context and load.** Each engine was started with its 262K-context configuration, alone on the machine, under the
  same memory limit.
- **Clock.** The harness sampled the SM clock every 0.5 s during each run. Every reading was at most 1500 MHz except
  one: 1777 MHz on GPU 0, the desktop card, at the start of one Project Maya pass. It fell in the 80 ms before the
  cap was reapplied, before the engine had started.

Quality: `frittata/bench/kl/`.

- **Tokens.** The same 2,048 forced tokens for every engine: 8 prompts × 256 continuation tokens (`set.json`). The
  long-prompt check adds 2 prompts of 15,734 and 18,112 tokens × 256 (`set-long.json`, from `make_long_corpus.py`).
- **Scoring.** Each engine read the prompt plus the forced continuation and wrote the log-probabilities of the next
  token at every position. Scorers:
  - FRITTATA and Strata: `force_check.py score` on their real decode path, with the drafter windows;
  - llama.cpp: `score_llamacpp.py`, one `/completion` per position with `n_probs`;
  - Project Maya: `score_maya.py`, its engine's `GEN … logprobs=20` line protocol.
- **Comparison.** `kl_table.py` compares each engine with llama.cpp, the reference. It uses KL(reference ‖ engine)
  over the reference's top-20 tokens, since 20 is the most Maya returns, and top-1 agreement over all positions.

### The engines compared

- **FRITTATA**: this repo at `main`, `frittata/make_config.py` profile. Before item 4 (the `frittata-0412-prefill`
  result files): commit `e7dcf8a71`, same profile.
- **Strata 04/12 + `qwen4-perf`**: FRITTATA's base, the same fork before the DFlash2 and one-session work.
  - Profile: its 2-slot production one (MTP rt-slim `--spec 2`, layer split 22).
  - Speed: measured one request at a time.
  - KL: scored with one slot.
- **Strata (upstream)**: [Niko1221/Strata](https://github.com/Niko1221/Strata) `7db5058` (2026-12-09), built with the
  same CMake options.
  - Files: the same trunk and pack files.
  - Options: int8 KV with 32K positions in VRAM, the same as FRITTATA. Its setup would choose 16K or 32K for this
    machine. The layer split was chosen by its server, with one slot.
  - Drafters, two runs:
    - *MTP*: its default settings for a Qwen4 GGUF, `--spec 3 --spec-min-p 0.5`. The drafter is the same MTP layer
      its installer builds, but taken from Unsloth's Q8_0 MTP file and packed with Strata's `mtp_qwen4_rt.py`. Its
      installer now builds it from the BF16 checkpoint instead;
    - *DFlash2*: opt-in upstream, the same Q8_0 pack as FRITTATA with upstream's defaults `--spec 6 --draft-conf 0.35`.
- **Project Maya**: [mw00/project-maya](https://github.com/mw00/project-maya) v1.2.13 (`b770796`, 2026-12-11).
  - Engine: its own Qwen4 engine, `maya-qwen4moe`, which reads the GGUF in place.
  - Config: what its setup wrote for this machine (`maya.sh --setup --model qwen4 --qwen4moe-quant UD-Q2_K_XL
    --context 262144`).
  - Options: Q8 KV, layer split across both cards, and the Q8_0 MTP drafter its setup downloads. Its first-start
    calibration chose MTP with a window of 2.
- **llama.cpp (Unsloth build)**: Unsloth's prebuilt `b13146-mix-b2e591c` (2026-12-11, CUDA 13).
  - Command: Unsloth's documented one for this model (`--load-mode mmap --lazy-mode on --spec-type draft-mtp
    --spec-draft-n-max 2`, the card's sampling) with `-c 262144 -ctk q8_0 -ctv q8_0 -np 1`.
  - One change: the guide's `-ot per_layer_token_embd=CPU` was dropped. With it, llama.cpp turns off its automatic
    memory fit, and at 262K context it ran out of VRAM on the second card. `--lazy-mode on` already reads that table
    from disk on demand.
  - Layers and KV were placed by `--fit`.

Footprint while serving 262K of context:

| engine | VRAM in use, GPU 0 / GPU 1 (GPU 0 includes ~0.5 GB of desktop) | RAM left free of 31 GB | weights |
|---|---|---:|---|
| FRITTATA | 10.0 / 9.3 GB | 15 GB | all experts in VRAM (`--resident-experts`), layer split 22 / 18 |
| Strata 04/12 + `qwen4-perf` | 11.1 / 10.5 GB | 8 GB | same, plus a second request slot |
| Strata upstream | 9.4 / 10.2-11.1 GB | 7 GB | its default `--expert-cache auto`: an expert cache in VRAM over a copy in RAM (99.5% hits) |
| llama.cpp | 10.8 / 11.0 GB | 25 GB | placed by `--fit`; the model is memory-mapped |
| Project Maya | 10.7 / 11.1 GB | 25 GB | reads the GGUF in place, layer split chosen by its setup |

FRITTATA, both Strata builds and llama.cpp (`--lazy-mode on`) read the 11.5 GB per-layer embedding table from the
SSD as needed; Project Maya keeps it in RAM.

## Limitations

- **One session.** Two requests queue. The 2-slot pipelined profile in `qwen4-perf` serves two at once, but slower
  each.
- **Prose gains least.** Drafters guess code and math well, but essays and explanations less so. There, FRITTATA is
  closest to the others.
- **Tuned for this machine.** The tensor-core tables (`STRATA_TC8`), the layer split and the drafter window were
  measured on 2× RTX 3060 at 1500 MHz. Other cards need their own measurements.
- **Only Linux + CUDA was tested.** Strata's other backends are untouched but unmeasured here.

## Credits and license

FRITTATA is a fork of [Strata](https://github.com/Niko1221/Strata) by Niko1221 and the Strata contributors, MIT
license (see [LICENSE](LICENSE)). The engine, server, conversion tools and nearly all of the code are theirs.

The other work this builds on:

- model: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Qwen;
- GGUF quantization: [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF);
- DFlash2 drafter: [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).

The model files keep their own licenses.
