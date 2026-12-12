#!/usr/bin/env python3
"""Teacher-forced next-token log-probabilities from a llama.cpp server, in the TSV format kl_table.py reads.

    python3 frittata/bench/kl/score_llamacpp.py URL set.json out.tsv [--top 64]

For each item of the set and each of its forced continuation tokens c[k], the server reads prompt + c[:k] (token ids,
no template applied: the set's prompts already carry the chat template) and returns the top log-probabilities of the
next token (`n_probs`, computed from the raw logits, before any sampler). `cache_prompt` makes each step read only the
one new token. Start the server without speculative decoding (`--spec-type none`) so the numbers are the model's own.
"""
import argparse
import json
import urllib.request


def post(url, body):
    req = urllib.request.Request(url.rstrip("/") + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("set")
    ap.add_argument("out")
    ap.add_argument("--top", type=int, default=64)
    a = ap.parse_args()
    items = json.load(open(a.set))["items"]
    lines, meta = [], []
    for it in items:
        first = len(lines)
        P, C = it["prompt"], it["cont"]
        for k in range(len(C)):
            r = post(a.url, {"prompt": P + C[:k], "n_predict": 1, "n_probs": a.top, "cache_prompt": True,
                             "temperature": 0.0, "post_sampling_probs": False})
            top = r["completion_probabilities"][0]["top_logprobs"]
            lp = {t["id"]: t["logprob"] for t in top}
            best = max(lp, key=lp.get)
            tgt = C[k]
            lines.append("\t".join([str(len(P) + k - 1), str(tgt), f"{lp.get(tgt, float('nan')):.9f}", str(best),
                                    f"{lp[best]:.9f}", "1", "0", "0"] + [f"{i}:{v:.6f}" for i, v in lp.items()]))
        meta.append({"id": it["id"], "kind": it["kind"], "first_line": first, "end_line": len(lines),
                     "prompt_len": len(P)})
        print(it["id"], len(C), "positions", flush=True)
    open(a.out, "w").write("\n".join(lines) + "\n")
    json.dump({"source": "llama.cpp /completion n_probs", "top": a.top, "items": meta}, open(a.out + ".meta.json", "w"))


if __name__ == "__main__":
    main()
