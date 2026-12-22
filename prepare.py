"""Extract reference sequences without executing upstream code."""
import ast
import hashlib
import urllib.request
import json
import sys
from pathlib import Path

def extract(source):
    def fields(call):
        return {k.arg:k.value for k in call.keywords}
    assignment = next(x for x in ast.parse(source).body if isinstance(x,ast.Assign))
    rows = []
    for task in assignment.value.elts:
        t = fields(task)
        rows.append(dict(goal=ast.literal_eval(t['instruction']),
                         tools=[ast.literal_eval(fields(a)['name']) for a in t['actions'].elts]))
    return rows

BASE = ("https://raw.githubusercontent.com/sierra-research/tau-bench/"
        "59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/retail/")
HASHES = {
    "train": "30880ce4e8d524dd0fdd18c1d3a5713551fc8638e82673de3e0fd1ab70046c6f",
    "dev": "87dfe578d0271e7b0b5dfb40621a5c0dcc0e8452a75b8f3f8d1dcf0abac4ff14",
    "test": "6f09468923c6cfb6162e94fe659264d6aee70816c18d51278fb4a581db7765a4",
}


if __name__ == "__main__":
    data = Path(__file__).parent / "data"
    data.mkdir(exist_ok=True)
    for split, digest in HASHES.items():
        name = f"tasks_{split}.py"
        if len(sys.argv) > 1:
            raw = Path(sys.argv[1], name).read_bytes()
        else:
            with urllib.request.urlopen(BASE + name, timeout=30) as response:
                raw = response.read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected contents for {name}")
        rows = extract(raw)
        (data / f"{split}.json").write_text(json.dumps(rows, indent=2))
        print(split, len(rows), sum(len(x["tools"]) for x in rows))
