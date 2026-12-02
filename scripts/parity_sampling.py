"""Top-k / top-p parity: Python filtering vs JS filtering.

The filtering logic must be identical in both languages: given the
same logits, the same top-k/top-p must give the same probabilities
(max abs diff < 1e-6). The random draws themselves use different
RNGs by design (torch.Generator in Python, an LCG in JS), so the
parity test covers the filter, not the draw.

Usage: python -m scripts.parity_sampling runs/final-s42/checkpoint.pt
Writes docs/parity_sampling.json.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from tinymind_lab.inference import apply_top_k_top_p, load_checkpoint

CASES = [
    {"top_k": None, "top_p": None},
    {"top_k": 1, "top_p": None},
    {"top_k": 5, "top_p": None},
    {"top_k": 10, "top_p": None},
    {"top_k": None, "top_p": 0.9},
    {"top_k": None, "top_p": 0.5},
    {"top_k": 5, "top_p": 0.9},
    {"top_k": 20, "top_p": 0.95},
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--prompt", default="First Citizen:")
    args = parser.parse_args()
    model, tokenizer, config, ckpt = load_checkpoint(args.checkpoint)
    model.eval()
    ids = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long)
    with torch.no_grad():
        logits, _ = model(ids)
    last = logits[0, -1, :].tolist()
    # Python side: filtered probabilities per case.
    py = {}
    for case in CASES:
        filtered = apply_top_k_top_p(
            torch.tensor(last), top_k=case["top_k"], top_p=case["top_p"])
        py[json.dumps(case, sort_keys=True)] = torch.softmax(filtered, -1).tolist()
    # JS side: same logits, same cases, via node + web/tinymind.js.
    payload = {"logits": last, "cases": CASES}
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.json"
        inp.write_text(json.dumps(payload))
        node = Path(__file__).resolve().parent.parent / "scripts" / "parity_sampling_node.js"
        out = subprocess.run(
            ["node", str(node), str(inp)], capture_output=True, text=True,
            check=True)
        js = json.loads(out.stdout)
    max_diff = 0.0
    results = []
    for case, js_probs in zip(CASES, js["results"]):
        key = json.dumps(case, sort_keys=True)
        diff = max(abs(a - b) for a, b in zip(py[key], js_probs))
        max_diff = max(max_diff, diff)
        results.append({"case": case, "max_abs_diff": diff})
    report = {
        "checkpoint": str(args.checkpoint),
        "prompt": args.prompt,
        "max_abs_diff": max_diff,
        "cases": results,
        "note": "Filtering logic only. Python draws use torch.Generator, "
                "JS draws use an LCG; the draws are deterministic per "
                "language but not identical across languages.",
    }
    Path("docs/parity_sampling.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if max_diff >= 1e-6:
        sys.exit(f"top-k/top-p parity FAILED: max diff {max_diff}")


if __name__ == "__main__":
    main()
