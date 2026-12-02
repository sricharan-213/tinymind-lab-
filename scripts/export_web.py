"""Export a run for the front-ends (single source of truth).

Reads a run directory (checkpoint.pt, config.json, history.json,
dataset.json, samples.txt, eval files) and writes:
  web/model.bin    - all weights as float32, in MANIFEST order
  web/MANIFEST.json - tensor names, shapes, offsets, dtype, params
  web/run_data.json - loss history, PCA points, samples, eval summary,
                      parameter counts, config, baselines
The browser page loads run_data.json and renders from it; it contains
no hardcoded numbers. Run: .venv/bin/python -m scripts.export_web <run_dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np

from tinymind_lab.inference import load_checkpoint
from tinymind_lab.viz import pca_points

ROOT = Path(__file__).resolve().parent.parent


def export_run(run_dir, web_dir=None):
    run_dir = Path(run_dir)
    web_dir = Path(web_dir) if web_dir else ROOT / "web"
    web_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, config, ckpt = load_checkpoint(run_dir / "checkpoint.pt")
    # Only parameters (not buffers like the causal mask): the mask is
    # rebuilt in JS from the config, and count_parameters() excludes it.
    state = dict(model.named_parameters())
    manifest = []
    offset = 0
    with open(web_dir / "model.bin", "wb") as f:
        for name, tensor in state.items():
            arr = tensor.detach().cpu().numpy().astype(np.float32)
            arr = np.ascontiguousarray(arr)
            f.write(arr.tobytes())
            manifest.append({
                "name": name, "shape": list(arr.shape),
                "offset": offset, "dtype": "float32",
                "numel": int(arr.size),
            })
            offset += arr.nbytes
    (web_dir / "MANIFEST.json").write_text(json.dumps({
        "params": int(sum(m["numel"] for m in manifest)),
        "checkpoint": str(run_dir / "checkpoint.pt"),
        "step": ckpt.get("step"),
        "val_loss": ckpt.get("val_loss"),
        "tensors": manifest,
    }, indent=2))

    def load_json(name, default=None):
        p = run_dir / name
        return json.loads(p.read_text()) if p.exists() else default

    run = load_json("run.json", {})
    history = load_json("history.json", {})
    dataset = load_json("dataset.json", {})
    eval_latest = None
    test_eval = None
    latest = load_json("latest.json")
    # latest.json may point at the test eval; the results table must
    # show the latest VAL eval (test numbers have their own line).
    for f in sorted((run_dir).glob("eval-*.json")):
        ev = json.loads(f.read_text())
        if ev.get("split") == "val":
            eval_latest = ev
        elif ev.get("split") == "test":
            test_eval = ev
    if eval_latest is None and latest and (run_dir / latest["eval_file"]).exists():
        eval_latest = json.loads((run_dir / latest["eval_file"]).read_text())
    points = pca_points(model.token_embed.weight).tolist()
    samples = (run_dir / "samples.txt").read_text() if (run_dir / "samples.txt").exists() else ""
    snapshots = sorted(p.name for p in (run_dir / "snapshots").glob("step-*.pt")) if (run_dir / "snapshots").exists() else []
    data = {
        "run_id": run.get("run_id"),
        "config": config.as_dict(),
        "params": int(sum(m["numel"] for m in manifest)),
        "chars": tokenizer.chars,
        "step": ckpt.get("step"),
        "val_loss": ckpt.get("val_loss"),
        "history": history,
        "dataset": dataset,
        "eval": eval_latest,
        "test_eval": test_eval,
        "samples": samples,
        "pca_points": points,
        "snapshots": snapshots,
        "run": run,
    }
    (web_dir / "run_data.json").write_text(json.dumps(data))
    print(f"exported {data['params']} params to {web_dir}")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--web-dir", default=None)
    args = parser.parse_args()
    export_run(args.run_dir, args.web_dir)


if __name__ == "__main__":
    main()
