#!/usr/bin/env python3
"""The two long prompts of the long-prompt KL check (set-long.json), as token ids.

Takes prompts.json's long_code and long_doc, keeps the first ~44K / ~55K characters of each (cut at a line end) plus
the prompt's closing question, applies the Qwen4 chat template and tokenizes with the pack's tokenizer.  The result
is 15,734 and 18,112 tokens: long enough for the prompt path's chunks, layer split and KV hand-off to all take part.

    python3 make_long_corpus.py PACK/tokenizer corpus.jsonl
    FC_TOPK=64 python3 terminal/tools/force_check.py gen RUN.json set-long.json --corpus corpus.jsonl \\
        --per-kind 1 --offset 0 --new 256
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "terminal" / "tools"))
import strata_tokenizer as ST  # noqa: E402

CUTS = (("long_code", "code", 44000), ("long_doc", "docs", 55000))


def load_tokenizer(tp: Path):
    vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (tp / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tp / "token_type.json").read_text())
    try:
        tcfg = json.loads((tp / "tokenizer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        tcfg = {}
    return ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None,
                        normalizer=tcfg.get("normalizer"))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    tok = load_tokenizer(Path(sys.argv[1]))
    prompts = json.load(open(HERE.parent / "prompts.json"))["long"]
    with open(sys.argv[2], "w") as out:
        for name, kind, chars in CUTS:
            text = prompts[name]
            question = text[text.rfind("\n\n"):]
            body = text[:chars]
            body = body[:body.rfind("\n")]
            ids = tok.encode("<|im_start|>user\n" + body + question + "<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
            out.write(json.dumps({"id": name + "16k", "kind": kind, "split": "held", "ids": ids}) + "\n")
            print(f"{name}: {len(ids)} tokens")


if __name__ == "__main__":
    main()
