"""Parity: PyTorch logits vs JS logits, written to docs/parity.json.

20 fixed prompts (including one longer than the context window).
The JS engine is run with Node (web/tinymind.js + a small runner that
loads web/model.bin + MANIFEST.json). Max absolute logit difference
is reported; do not claim "<0.001" anywhere until this file proves it.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = [
    "First Citizen:", "Hello", "The", "To be, or not to be,",
    "KING", "ROMEO:", "I love you", "Once upon a time",
    "The quick brown fox jumps over the lazy dog.",
    "What is the meaning of life?",
    "Shall I compare thee to a summer's day?",
    "Friends, Romans, countrymen, lend me your ears;",
    "It was the best of times, it was the worst of times,",
    "Call me Ishmael.", "In the beginning God created",
    "All the world's a stage, and all the men and women",
    "xyz q", "A", "To be or not to be, that is the question",
    # longer than the context window (64): only the last 64 chars are seen
    "First Citizen: Before we proceed any further, hear me speak, "
    "for I have heard the rumour spread throughout the city.",
]

NODE_RUNNER = r"""
const fs = require("fs");
const { TinyMindJS } = require("./web/tinymind.js");
const manifest = JSON.parse(fs.readFileSync("web/MANIFEST.json", "utf8"));
const runData = JSON.parse(fs.readFileSync("web/run_data.json", "utf8"));
const buf = fs.readFileSync("web/model.bin");
const tensors = {};
for (const t of manifest.tensors) {
  const n = t.shape.reduce((a, b) => a * b, 1);
  tensors[t.name] = { data: new Float32Array(buf.buffer, buf.byteOffset + t.offset, n), shape: t.shape };
}
const model = new TinyMindJS(runData.config, tensors);
const prompts = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const chars = runData.chars;
const out = prompts.map(p => {
  const ids = [...p].map(c => chars.indexOf(c)).filter(i => i >= 0);
  const vis = ids.slice(-runData.config.block_size);
  return Array.from(model.nextLogits(vis));
});
console.log(JSON.stringify(out));
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--out", default="docs/parity.json")
    args = parser.parse_args()
    from tinymind_lab.inference import load_checkpoint
    ckpt_path = (Path(args.run_dir) / "checkpoint.pt") if args.run_dir else ROOT / "runs" / "small" / "checkpoint.pt"
    # web/ must already be exported for this run
    model, tokenizer, config, ckpt = load_checkpoint(ckpt_path)
    prompts_path = ROOT / ".parity_prompts.json"
    prompts_path.write_text(json.dumps(PROMPTS))
    runner = ROOT / ".parity_runner.js"
    runner.write_text(NODE_RUNNER)
    try:
        proc = subprocess.run(
            ["node", str(runner), str(prompts_path)],
            cwd=ROOT, capture_output=True, text=True, timeout=300,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"node runner failed: {proc.stderr[-2000:]}")
        js_logits = json.loads(proc.stdout)
    finally:
        prompts_path.unlink(missing_ok=True)
        runner.unlink(missing_ok=True)
    per_prompt = []
    max_diff = 0.0
    with torch.no_grad():
        model.eval()
        for prompt, js in zip(PROMPTS, js_logits):
            ids = torch.tensor([tokenizer.encode(prompt[-config.block_size:])], dtype=torch.long)
            logits, _ = model(ids)
            ref = logits[0, -1, :].tolist()
            diff = max(abs(a - b) for a, b in zip(ref, js))
            max_diff = max(max_diff, diff)
            per_prompt.append({"prompt": prompt, "max_abs_diff": diff})
    result = {
        "checkpoint": str(ckpt_path),
        "step": ckpt.get("step"),
        "val_loss": ckpt.get("val_loss"),
        "params": ckpt.get("params"),
        "n_prompts": len(PROMPTS),
        "max_abs_logit_diff": max_diff,
        "per_prompt": per_prompt,
        "torch_version": torch.__version__,
        "node_version": subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip(),
        "claim": f"max abs logit diff {max_diff:.6f}",
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
