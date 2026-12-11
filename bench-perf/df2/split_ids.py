"""prompts.json -> NAME.prompt.ids; after gen: NAME.seq.json, NAME.first.ids (2 tokens), NAME.rest.ids"""
import json, re, sys
from pathlib import Path
W = Path(sys.argv[1]); step = sys.argv[2]; names = sys.argv[3].split(",")
P = json.load(open(W.parent / "prompts.json"))
for name in names:
    pids = P[name]["ids"]
    if step == "prompt":
        (W / f"{name}.prompt.ids").write_text(",".join(map(str, pids)))
        continue
    txt = (W / f"gen_{name}.txt").read_text()
    m = re.search(r"^output  :(.*)$", txt, re.M)
    out = [int(x) for x in m.group(1).split()] if m else []
    seq = pids + out
    json.dump({"prompt": pids, "out": out}, open(W / f"{name}.seq.json", "w"))
    (W / f"{name}.first.ids").write_text(",".join(map(str, seq[:2])))
    (W / f"{name}.rest.ids").write_text(",".join(map(str, seq[2:])))
    print(name, "prompt", len(pids), "generated", len(out), "tail", out[-3:])
    if not out:
        sys.exit("no generated tokens for %s: see gen_%s.err" % (name, name))
