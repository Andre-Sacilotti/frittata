#!/usr/bin/env python3
"""Write FRITTATA's run config (the file `terminal/serve/server.py --config` reads) for the files frittata/prepare.sh made.

    python3 frittata/make_config.py --models MODELS_DIR [--out frittata.json] [--port 18121] [--context 262144]

The engine options and the STRATA_* switches below are the measured profile (README.md, "What was changed"); every
switch is off by default in the engine, so without them this is Strata's 04/12 Qwen4 path.
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

ENV = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "STRATA_NO_ARENA_THP": "1",
    # qwen4-perf (2026-12-06): small-window decode kernels, pipelined PLE rows, router and expert-chunk tuning
    "STRATA_ROUTE_WIN": "1",
    "STRATA_GRAPH_PRIO": "1",
    "STRATA_ROUTER_FAST": "1",
    "STRATA_BATCH_SIDE_MIXER": "1",
    "STRATA_PIPE_PLE_PREFETCH": "1",
    "STRATA_PLE_AFTER_LAUNCH": "1",
    "STRATA_GR_DOWN_RPW": "1",
    "STRATA_GR_UP_PF": "1",
    "STRATA_B6_WARP": "4",
    "STRATA_EXP_CH": "9",
    "STRATA_MMVQ_IL_PF": "3",
    "STRATA_MMVQ_IL_ROWS": "13:2:0,0,2,2,2;13:3:0,0,2,2,2;13:4:0,0,2,2,2;13:5:0,0,2,2,2;13:6:0,0,2,2,2;"
                           "13:7:2,0,2,2,2;13:8:2,0,2,2,2;14:5:0,0,0,0,2;14:6:0,0,0,0,2;14:7:0,0,0,0,1;14:8:0,0,0,0,1",
    "STRATA_PIPED_LOOKUP": "1",
    # qwen4-solo (2026-12-11): 5-8 column windows, INT8 tensor-core GEMV, async split commit, fused router, HC read
    "STRATA_B6_WARP_WIDE": "1",
    "STRATA_MMVQ_IL_PF_WIDE": "3,3,0,0",
    "STRATA_DENSE_I8_TC_MIN_T": "8",
    "STRATA_TC8": "13:512:4;13:0:3;14:0:2;8:8192:3;8:2048:4;8:512:3",
    "STRATA_DF2_TC8": "1",
    "STRATA_SPLIT_COMMIT_ASYNC": "1",
    "STRATA_ROUTER_FUSED": "1",
    "STRATA_HC_TC8DOWN": "4",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="the folder given to frittata/prepare.sh")
    ap.add_argument("--out", default="frittata.json")
    ap.add_argument("--exe", default=str(REPO / "build" / "strata"))
    ap.add_argument("--port", type=int, default=18121)
    ap.add_argument("--context", type=int, default=262144)
    ap.add_argument("--kv-resident", type=int, default=32768, help="KV positions kept in VRAM; the rest in pinned RAM")
    ap.add_argument("--layer-split", default="22", help="decoder layers on GPU 0; the rest on GPU 1")
    a = ap.parse_args()
    m = Path(a.models).resolve()
    q, d = m / "Qwen4-35B-A3B-GGUF", m / "Qwen4-35B-A3B-Dflash2"
    trunk = str(q / "qwen4-35b-a3b-trunk40-q2.gguf")
    cfg = {
        "exe": a.exe,
        "args": [
            "--pack", str(q / "pack-trunk40-q2"),
            "--native", trunk,
            "--native-dense-gguf", trunk,
            "--ple-gguf", str(q / "UD-Q2_K_XL" / "Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf"),
            "--expert-profile", str(q / "expert-profile-qwen4.bin"),
            "--expert-cache", "auto",
            "--prefill", "4096",
            "--max-context", str(a.context),
            "--kv", "int8",
            "--vram-reserve-mib", "512",
            "--resident-experts",
            "--kv-resident", str(a.kv_resident),
            "--conversation-cache-mib", "3800",
            "--mtp-draft-vocab", str(REPO / "terminal" / "data" / "draft_vocab_enpt.bin"),
        ],
        "cwd": str(REPO),
        "gpu": [0, 1],
        "gpus_asked": True,
        "layer_split": a.layer_split,
        "parallel": 1,
        "model_name": "qwen4-35b-a3b-q2-frittata",
        "port": a.port,
        "tokenizer": str(q / "pack-trunk40-q2" / "tokenizer"),
        "env": ENV,
        "drafting": "dflash2",
        "dflash2": {"pack": str(d / "pack" / "qwen4-df2-q8.pack"), "family": "qwen4", "tap": "block-input"},
        "user_args": ["--spec", "8", "--draft-conf", "0.5"],
    }
    for p in [cfg["exe"], *[x for x in cfg["args"] if x.startswith("/")], cfg["dflash2"]["pack"]]:
        if not Path(p).exists():
            print("warning: not found yet:", p)
    Path(a.out).write_text(json.dumps(cfg, indent=1) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
