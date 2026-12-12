#!/usr/bin/env python3
"""KL divergence and top-1 agreement between teacher-forced log-probability files (one per engine).

    python3 frittata/bench/kl/kl_table.py --ref NAME=ref.tsv NAME=arm.tsv [NAME=arm.tsv ...] [--top 20]

Every file holds, for the same forced token ids (set.json), each position's top log-probabilities (TSV: position,
target, ..., then `id:logprob` pairs from the ninth field on; meta in FILE.meta.json). Both sides are cut to their
`--top` most likely tokens (20 by default: the most any of the compared servers returns), and

    KL(ref || arm) = sum over the reference's top tokens of p_ref * (log p_ref - log p_arm)

with a token missing from the arm's list counted at the arm's lowest listed log-probability. The mass outside the
reference's top tokens is left out, the same way for every arm, so the numbers compare across rows (and read a
little low against a full-vocabulary KL). Printed: the mean over all positions, the median of the per-prompt means,
and the share of positions where both put the same token first.
"""
import argparse
import gzip
import json
import math
import statistics


def load(tsv, top):
    meta = json.load(open(tsv + ".meta.json"))
    lines = (gzip.open(tsv, "rt") if tsv.endswith(".gz") else open(tsv)).read().split("\n")
    out = {}
    for it in meta["items"]:
        rows = {}
        for line in lines[it["first_line"]:it["end_line"]]:
            f = line.split("\t")
            if len(f) < 9:
                continue
            d = {int(a): float(b) for a, b in (x.split(":") for x in f[8:])}
            rows[int(f[0])] = dict(sorted(d.items(), key=lambda kv: -kv[1])[:top])
        out[it["id"]] = (it.get("kind", ""), rows)
    return out


def compare(ref, arm):
    tot = n = agree = 0
    per_kind, per_item = {}, {}
    for rid, (kind, rr) in ref.items():
        ra = arm.get(rid, ("", {}))[1]
        for pos, dr in rr.items():
            da = ra.get(pos)
            if not da:
                continue
            floor = min(da.values())
            s = sum(math.exp(lp) * (lp - da.get(i, floor)) for i, lp in dr.items())
            a1 = max(dr, key=dr.get) == max(da, key=da.get)
            tot += s; n += 1; agree += a1
            per_item.setdefault(rid, []).append(s)
            k = per_kind.setdefault(kind, [0.0, 0, 0])
            k[0] += s; k[1] += 1; k[2] += a1
    med = statistics.median(statistics.mean(v) for v in per_item.values()) if per_item else float("nan")
    return tot / max(n, 1), med, n, agree / max(n, 1), {k: (v[0] / v[1], v[2] / v[1]) for k, v in per_kind.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    rname, rpath = a.ref.split("=", 1)
    ref = load(rpath, a.top)
    print(f"reference: {rname} (top {a.top})")
    for spec in a.arms:
        name, path = spec.split("=", 1)
        m, med, n, ag, pk = compare(ref, load(path, a.top))
        kinds = ", ".join(f"{k} {v[0]:.4f}/{100 * v[1]:.1f}%" for k, v in sorted(pk.items()))
        print(f"{name}: KL mean {m:.4f}, median of the prompts {med:.4f}, top-1 {100 * ag:.1f}% over {n} positions  ({kinds})")


if __name__ == "__main__":
    main()
