"""Chat-templated prompt ids for the Qwen4 DFlash2 acceptance test (the server's tokenizer and template, thinking on)."""
import json, sys
from pathlib import Path
REPO = Path("/home/andre/strata/wt/strata-qwen4-df2/terminal")
sys.path.insert(0, str(REPO / "tools")); sys.path.insert(0, str(REPO))
import strata_tokenizer as ST
from serve.frontend import ChatTemplate
tp = Path("/home/andre/strata/models/Qwen4-35B-A3B-GGUF/pack-trunk40-q2/tokenizer")
vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
tokens = [None] * len(vocab)
for t, i in vocab.items(): tokens[i] = t
merges = (tp / "merges.txt").read_text(encoding="utf-8").split("\n")
types = json.loads((tp / "token_type.json").read_text())
tok = ST.Tokenizer(tokens, merges, types)
tpl = ChatTemplate(tp / "chat_template.jinja")
PROMPTS = {
  "code_py": "Write a Python function that reads a web server log file, parses the ISO-8601 timestamps and returns the five busiest one-minute windows with their request counts. Include a small pytest test.",
  "refactor": "Here is a Python function:\n\n```python\ndef load(path):\n    f = open(path)\n    data = []\n    for line in f.readlines():\n        if line.strip() != '':\n            parts = line.split(',')\n            data.append({'id': int(parts[0]), 'name': parts[1].strip(), 'score': float(parts[2])})\n    f.close()\n    return data\n```\n\nRefactor it: use a context manager, the csv module, type hints and a dataclass, skip malformed rows with a warning, and show the full new file.",
  "explain": "Explain how a write-ahead log makes a database crash-safe, and what fsync has to do with it. Keep it clear for a junior developer.",
  "math": "A train leaves city A at 9:00 at 80 km/h. A second train leaves city B, 450 km away, at 10:30 toward A at 95 km/h. When and where do they meet? Work it out step by step and check the result.",
}
out = {}
for name, text in PROMPTS.items():
    s = tpl.render([{"role": "user", "content": text}])
    ids = tok.encode(s, parse_special=True)
    out[name] = {"ids": ids, "text": s}
    print(name, len(ids), repr(s[-50:]))
json.dump(out, open(sys.argv[1], "w"))
