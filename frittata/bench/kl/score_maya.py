#!/usr/bin/env python3
"""Teacher-forced next-token log-probabilities from Project Maya's Qwen4 engine (maya-qwen4moe), in the TSV format
kl_table.py reads.

    python3 frittata/bench/kl/score_maya.py maya-qwen4-<quant>.json set.json out.tsv

Maya's HTTP server returns at most 20 log-probabilities and only for chat requests, so this talks to the engine
program directly, with the run config its setup wrote: one `GEN 1 temperature=0 logprobs=20 <ids>` line per forced
position (the engine's line protocol, docs/qwen4moe/PROTOCOL.md), and the `LP` line that follows the token. The
numbers are the engine's log-softmax over the whole vocabulary at temperature 1 (PROTOCOL.md 4.5). Drafting, the
picture reader and the refusal direction are left out of this start: none of them changes a log-probability.
"""
import argparse
import json
import os
import subprocess
import sys

DROP = {"--mtp": 1, "--mmproj": 1, "--ablate": 1, "--ablate-default": 1, "--drafting": 1, "--cal-file": 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("set")
    ap.add_argument("out")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    args, it = [], iter(cfg["args"])
    for x in it:
        if x in DROP:
            next(it, None)
            continue
        args.append(x)
    args += ["--drafting", "off"]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, cfg.get("gpu", [0]))))
    if cfg.get("lib_dirs"):
        env["LD_LIBRARY_PATH"] = ":".join(cfg["lib_dirs"] + [env.get("LD_LIBRARY_PATH", "")])
    p = subprocess.Popen([cfg["exe"]] + args, cwd=cfg.get("cwd"), env=env, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1)
    for line in p.stdout:
        if line.startswith("READY"):
            break
    else:
        sys.exit("engine exited before READY")
    items = json.load(open(a.set))["items"]
    lines, meta = [], []
    for item in items:
        first = len(lines)
        P, C = item["prompt"], item["cont"]
        for k in range(len(C)):
            ids = P + C[:k]
            p.stdin.write(f"GEN 1 temperature=0 logprobs=20 {','.join(map(str, ids))}\n")
            p.stdin.flush()
            lp = None
            for line in p.stdout:
                f = line.split()
                if not f:
                    continue
                if f[0] == "LP":
                    lp = {int(x.split(":")[0]): float(x.split(":")[1]) for x in f[3:]}
                elif f[0] == "ERR":
                    sys.exit(f"engine error at {item['id']} {k}: {line.strip()}")
                elif f[0] == "DONE":
                    break
            best = max(lp, key=lp.get)
            tgt = C[k]
            lines.append("\t".join([str(len(P) + k - 1), str(tgt), f"{lp.get(tgt, float('nan')):.9f}", str(best),
                                    f"{lp[best]:.9f}", "1", "0", "0"] + [f"{i}:{v:.6f}" for i, v in lp.items()]))
        meta.append({"id": item["id"], "kind": item["kind"], "first_line": first, "end_line": len(lines),
                     "prompt_len": len(P)})
        print(item["id"], len(C), "positions", flush=True)
    p.stdin.close()
    p.wait(timeout=120)
    open(a.out, "w").write("\n".join(lines) + "\n")
    json.dump({"source": "maya-qwen4moe GEN logprobs=20", "top": 20, "items": meta}, open(a.out + ".meta.json", "w"))


if __name__ == "__main__":
    main()
