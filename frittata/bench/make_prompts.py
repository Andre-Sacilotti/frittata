#!/usr/bin/env python3
"""Build bench/prompts.json: the short decode prompts (one per kind of text) and the long prefill prompts.

    python3 frittata/bench/make_prompts.py [--repo .] [--out frittata/bench/prompts.json]

The long prompts are cut from files of this repository at the fork's base commit (Strata ac85058ca), so they are the
same bytes on every machine and do not change when FRITTATA's own sources change.
"""
import argparse
import json
import subprocess

BASE = "ac85058cad203cbd5aa2ea726fe2156a162eb0ef"

SHORT = {
    "code": "Write a Python function that reads a web server log file, parses the ISO-8601 timestamps and returns the "
            "five busiest one-minute windows with their request counts. Include a small pytest test.",
    "refactor": "Here is a Python function:\n\n```python\ndef load(path):\n    f = open(path)\n    data = []\n"
                "    for line in f.readlines():\n        if line.strip() != '':\n            parts = line.split(',')\n"
                "            data.append({'id': int(parts[0]), 'name': parts[1].strip(), 'score': float(parts[2])})\n"
                "    f.close()\n    return data\n```\n\nRefactor it: use a context manager, the csv module, type hints "
                "and a dataclass, skip malformed rows with a warning, and show the full new file.",
    "explain": "Explain how a write-ahead log makes a database crash-safe, and what fsync has to do with it. Keep it "
               "clear for a junior developer.",
    "math": "A train leaves city A at 9:00 at 80 km/h. A second train leaves city B, 450 km away, at 10:30 toward A at "
            "95 km/h. When and where do they meet? Work it out step by step and check the result.",
    "essay": "Write a long, detailed essay about the history of lighthouses, from the ancient world to automated "
             "beacons. Keep writing until you are stopped.",
}

CODE_FILES = [  # CUDA sources of the base commit, in this order, until the size is reached
    "engine/src/kernels/cuda/fused_gr.cu", "engine/src/kernels/cuda/native_mmvq.cu",
    "engine/src/kernels/cuda/dflash2.cu", "engine/src/kernels/cuda/iq_kernels.cu",
]
DOC_FILES = ["docs/QWEN4_35B.md", "docs/DETAILS.md", "docs/MODELS.md", "README.md"]


def show(repo, path):
    return subprocess.run(["git", "-C", repo, "show", f"{BASE}:{path}"], check=True, capture_output=True,
                          text=True).stdout


def cut(repo, files, n_chars):
    out = ""
    for f in files:
        out += f"\n// ===== {f} =====\n" + show(repo, f)
        if len(out) >= n_chars:
            break
    return out[:n_chars]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default="frittata/bench/prompts.json")
    a = ap.parse_args()
    code = cut(a.repo, CODE_FILES, 150000)
    docs = cut(a.repo, DOC_FILES, 130000)
    mix = cut(a.repo, CODE_FILES, 190000) + "\n\n" + cut(a.repo, DOC_FILES, 190000)
    long = {
        "long_code": "Below is part of a CUDA code base.\n\n```cuda\n" + code + "\n```\n\nExplain what the first kernel "
                     "in the code computes and how its blocks split the work, then suggest one concrete optimization "
                     "with a code sketch.",
        "long_doc": "Below is a set of technical documents.\n\n" + docs + "\n\nSummarize the documents' main findings "
                    "about decode speed in a table, then list three open questions they leave.",
        "long_mix": "Below are CUDA sources and the documents that describe them.\n\n" + mix + "\n\nWhich of the "
                    "documented speed claims can you check against the code shown? Name three and say what in the "
                    "code supports each one.",
    }
    json.dump({"short": SHORT, "long": long}, open(a.out, "w"), indent=1)
    print({k: len(v) for k, v in long.items()})


if __name__ == "__main__":
    main()
