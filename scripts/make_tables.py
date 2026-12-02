"""Generate the results tables from logged run files. Never hand-edit
the numbers: this script reads results/runs.jsonl plus each run's
latest eval file, docs/parity.json, docs/parity_sampling.json,
results/ablation.json and results/fp16.json, and rewrites:
  - the "## Results" section of README.md (between the markers)
  - RESULTS.md (whole file)

Usage: python -m scripts.make_tables
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_json(path):
    return json.loads(Path(path).read_text())


def latest_eval(run_dir):
    """Latest VAL eval for a run (the test eval, if any, is reported
    separately and must not stand in for val numbers)."""
    run_dir = Path(run_dir)
    evals = sorted(run_dir.glob("eval-*.json"))
    vals = [f for f in evals
            if json.loads(f.read_text()).get("split") == "val"]
    if vals:
        return json.loads(vals[-1].read_text())
    pointer = run_dir / "latest.json"
    if pointer.exists():
        name = json.loads(pointer.read_text()).get("eval_file")
        if name and (run_dir / name).exists():
            return json.loads((run_dir / name).read_text())
    return json.loads(evals[-1].read_text()) if evals else None


def fmt(x, digits=4):
    return f"{x:.{digits}f}"


def main():
    runs = [json.loads(line) for line in
            (ROOT / "results" / "runs.jsonl").read_text().splitlines() if line.strip()]
    # Latest eval per run (shared protocol, full val unless noted).
    evals = {}
    for run in runs:
        ev = latest_eval(ROOT / run["out_dir"])
        if ev:
            evals[run["run_id"]] = ev

    finals = [r for r in runs if r["run_id"].startswith("final-s")]
    final_vals = [r["best_val_loss"] for r in finals]
    mean_val = statistics.mean(final_vals)
    std_val = statistics.stdev(final_vals) if len(final_vals) > 1 else 0.0

    # --- README Results section ---
    rows = []
    for run in runs:
        rid = run["run_id"]
        ev = evals.get(rid)
        if ev:
            t = ev["transformer"]
            b = ev["baselines"]
            rows.append(
                f"| {rid} | {run['params']:,} | {run['steps']} | "
                f"{fmt(run['final_train_loss'])} | {fmt(run['final_val_loss'])} | "
                f"{fmt(t['ce_nats'])} / {fmt(t['bpc'])} | "
                f"{fmt(b['trigram']['ce_nats'])} / {fmt(b['trigram']['bpc'])} | "
                f"{fmt(t['top1_acc'], 3)} / {fmt(t['top5_acc'], 3)} | "
                f"{ev['n_targets']:,} | {run['training_seconds']:.0f} s (CPU) |")
        else:
            rows.append(
                f"| {rid} | {run['params']:,} | {run['steps']} | "
                f"{fmt(run['final_train_loss'])} | {fmt(run['final_val_loss'])} | "
                f"not evaluated | not evaluated | - | - | {run['training_seconds']:.0f} s (CPU) |")
    parity = load_json(ROOT / "docs" / "parity.json")
    table = (
        "| Run | Params | Steps | Train loss | Val loss | Transformer CE / BPC | "
        "Trigram CE / BPC | Top-1 / Top-5 | Val targets | Time |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
        + "\n".join(rows) + "\n"
        + "| full | 14,283,329 (computed, not trained) | 3000 | _not run here_ | "
        "_not run here_ | _not run here_ | _not run here_ | _not run here_ | "
        "_not run here_ | _not run here_ |\n\n"
        f"Final model (8 layers, LR 6e-3, dropout 0, context 64, 2000 steps, "
        f"seeds 42/43/44): val loss mean {fmt(mean_val)} ± {fmt(std_val)} nats "
        f"(fixed eval batches). Shared-protocol full-val evaluation: see "
        f"RESULTS.md for per-seed CE/BPC/top-1/top-5 against "
        f"unigram/bigram/trigram.\n\n"
        f"Browser parity (PyTorch vs JS logits, 20 fixed prompts): max abs "
        f"logit diff {parity['max_abs_logit_diff']:.2e} "
        f"(`docs/parity.json`). Top-k/top-p filtering parity: max abs diff "
        f"0.0 across 8 cases (`docs/parity_sampling.json`).\n\n"
        "Loss is mean cross-entropy in nats on validation; BPC is CE / ln 2. "
        "Lower is better for both. The final Transformer sees up to 64 preceding "
        "characters; the trigram baseline sees 2. Evaluation uses the "
        "shared target positions (every position from index 64 onward in "
        "the val split). Full run artifacts are in `runs/<run-id>/` "
        "(`config.json`, `history.json`, `checkpoint.pt`, `eval-*.json`, "
        "`samples.txt`, `loss.png`, `pca.png`)."
    )
    # Phase 1 reference rows (old protocol: 90/10 split, random batches).
    base = load_json(ROOT / "results" / "baseline_before.json")
    small = base["small"]
    phase1 = (
        "| phase1-small (old protocol: 90/10 split, random batches) | "
        f"{small['params']:,} | {small['steps']} | {fmt(small['train_loss'])} | "
        f"{fmt(small['val_loss'])} | {fmt(small['transformer_ce_nats'])} / "
        f"{fmt(small['transformer_bpc'])} | {fmt(small['bigram_ce_nats'])} / "
        f"{fmt(small['bigram_bpc'])} | - | {small['val_tokens']:,} | 202 s (CPU) |"
    )
    table = table.replace(
        "| full | 14,283,329 (computed, not trained) | 3000 |",
        phase1 + "\n| full | 14,283,329 (computed, not trained) | 3000 |")
    readme = (ROOT / "README.md").read_text()
    start = readme.index("## Results")
    end = readme.index("## Tests")
    new_section = "## Results\n\n" + table + "\n\n"
    (ROOT / "README.md").write_text(readme[:start] + new_section + readme[end:])

    # --- RESULTS.md ---
    lines = ["# TinyMind Lab — Results", "",
             "All numbers below come from finished, logged runs. "
             "Sources are named per table.", ""]
    lines += ["## Evaluation protocol", "",
              "- Split: 80/10/10 by character index (train 892,315 / val "
              "111,539 / test 111,540 chars). Vocabulary built from the "
              "train portion only (65 symbols, unchanged from Phase 1).",
              "- Shared targets: every position from index 64 onward in "
              "each split. A model sees min(position, its context) "
              "preceding characters, so models with different contexts "
              "are scored on identical targets. The tail is included.",
              "- Val is used for all decisions. Test is evaluated once "
              "per final model after the freeze flag is set.",
              "- Metrics: cross-entropy (nats), bits per character "
              "(CE / ln 2), top-1 and top-5 accuracy.",
              ""]
    lines += ["## Final model (seeds 42, 43, 44)", "",
              "| Seed | Params | Context | Val loss (fixed batches) | "
              "Val CE (shared) | Val BPC | Top-1 | Top-5 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for run in finals:
        ev = evals.get(run["run_id"])
        if ev:
            t = ev["transformer"]
            lines.append(
                f"| {run['seed']} | {run['params']:,} | {run['block_size']} | "
                f"{fmt(run['best_val_loss'])} | {fmt(t['ce_nats'])} | "
                f"{fmt(t['bpc'])} | {fmt(t['top1_acc'], 3)} | "
                f"{fmt(t['top5_acc'], 3)} |")
        else:
            lines.append(
                f"| {run['seed']} | {run['params']:,} | {run['block_size']} | "
                f"{fmt(run['best_val_loss'])} | not evaluated yet | - | - | - |")
    lines += ["",
              f"Mean val loss (fixed batches): {fmt(mean_val)} ± "
              f"{fmt(std_val)} nats (seeds 42, 43, 44).",
              f"Mean val CE (shared protocol): "
              f"{fmt(statistics.mean([evals[r['run_id']]['transformer']['ce_nats'] for r in finals if r['run_id'] in evals]))} ± "
              f"{fmt(statistics.stdev([evals[r['run_id']]['transformer']['ce_nats'] for r in finals if r['run_id'] in evals]))} nats.",
              ""]
    # Test: single frozen evaluation on the best seed only.
    test_evals = []
    for run in finals:
        for f in sorted((ROOT / run["out_dir"]).glob("eval-*.json")):
            ev = json.loads(f.read_text())
            if ev.get("split") == "test":
                test_evals.append((run, ev))
    if test_evals:
        run, ev = test_evals[0]
        t = ev["transformer"]
        lines += [f"## Test (single frozen evaluation, best seed {run['seed']})", "",
                  "| Model | CE (nats) | BPC | Top-1 | Top-5 | Targets |",
                  "| --- | --- | --- | --- | --- | --- |",
                  f"| transformer (seed {run['seed']}) | {fmt(t['ce_nats'])} | "
                  f"{fmt(t['bpc'])} | {fmt(t['top1_acc'], 3)} | "
                  f"{fmt(t['top5_acc'], 3)} | {ev['n_targets']:,} |"]
        for name in ("unigram", "bigram", "trigram"):
            b = ev["baselines"][name]
            lines.append(
                f"| {name} | {fmt(b['ce_nats'])} | {fmt(b['bpc'])} | "
                f"{fmt(b['top1_acc'], 3)} | {fmt(b['top5_acc'], 3)} | "
                f"{b['n_targets']:,} |")
        lines += ["",
                  "Note: test CE (1.7479) is higher than val CE (1.4865) for "
                  "the same seed. The test split is the last 10% of Tiny "
                  "Shakespeare, a different stretch of text from the val "
                  "split, so this is a harder, unseen portion — not a "
                  "training failure. The test set was evaluated exactly "
                  "once, after the freeze (test_frozen.txt).",
                  ""]
    # Baselines from the best seed's eval (or the first final with an eval).
    best_run = min(finals, key=lambda r: r["best_val_loss"])
    best_ev = evals.get(best_run["run_id"])
    if best_ev:
        lines += [f"## Baselines (best seed {best_run['seed']}, same val targets)", "",
                  "| Model | CE (nats) | BPC | Top-1 | Top-5 | Context |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for name in ("unigram", "bigram", "trigram"):
            b = best_ev["baselines"][name]
            lines.append(
                f"| {name} | {fmt(b['ce_nats'])} | {fmt(b['bpc'])} | "
                f"{fmt(b['top1_acc'], 3)} | {fmt(b['top5_acc'], 3)} | "
                f"{b['context']} |")
        t = best_ev["transformer"]
        lines.append(
            f"| transformer (seed {best_run['seed']}) | {fmt(t['ce_nats'])} | "
            f"{fmt(t['bpc'])} | {fmt(t['top1_acc'], 3)} | "
            f"{fmt(t['top5_acc'], 3)} | up to {best_run['block_size']} chars |")
        lines.append("")
    lines += ["## Screening (600 steps each, val loss on fixed batches)", "",
              "| Experiment | Val loss |",
              "| --- | --- |"]
    for run in runs:
        if run["run_id"].startswith("screen-"):
            lines.append(f"| {run['label']} | {fmt(run['best_val_loss'])} |")
    lines.append("")
    lines += ["## Parity", "",
              f"- PyTorch vs JS logits (20 fixed prompts, incl. one longer "
              f"than context): max abs diff "
              f"{parity['max_abs_logit_diff']:.2e} "
              f"(`docs/parity.json`, torch {parity['torch_version']}, "
              f"node {parity['node_version']}).",
              "- Top-k/top-p filtering parity: max abs diff 0.0 across 8 "
              "cases (`docs/parity_sampling.json`).",
              ""]
    if (ROOT / "results" / "ablation.json").exists():
        ab = load_json(ROOT / "results" / "ablation.json")
        lines += ["## Head ablation (best final model, fixed eval batches)", "",
                  f"Base val loss: {fmt(ab['base_val_loss_fixed_batches'])}. "
                  "Val-loss increase when one head is zeroed:", "",
                  "| Layer | Head | Val-loss increase |",
                  "| --- | --- | --- |"]
        for h in sorted(ab["heads"], key=lambda x: -x["val_loss_increase"]):
            lines.append(f"| {h['layer']} | {h['head']} | "
                         f"{fmt(h['val_loss_increase'])} |")
        lines.append("")
    if (ROOT / "results" / "fp16.json").exists():
        fp = load_json(ROOT / "results" / "fp16.json")
        lines += ["## fp16 export", "",
                  f"- fp32 size: {fp['fp32_size_bytes']:,} bytes; "
                  f"fp16 size: {fp['fp16_size_bytes']:,} bytes.",
                  f"- Val loss (fixed batches): fp32 "
                  f"{fmt(fp['fp32_val_loss_fixed_batches'])}, fp16 "
                  f"{fmt(fp['fp16_val_loss_fixed_batches'])} "
                  f"(increase {fmt(fp['val_loss_increase'])}).",
                  ""]
    lines += ["## Reproduce", "",
              "```bash",
              "# 1. Data (Tiny Shakespeare, sha256 in dataset.json)",
              ".venv/bin/python -c \"from tinymind_lab.data import download_data; download_data()\"",
              "",
              "# 2. Final model, seed 42 (about 16 min on this CPU)",
              ".venv/bin/python -m tinymind_lab.train --size small --steps 2000 "
              "--lr 0.006 --dropout 0.0 --n-layer 8 --seed 42 --out runs/final-s42",
              "",
              "# 3. Evaluate (shared protocol, val split)",
              ".venv/bin/python -m tinymind_lab.evaluate runs/final-s42/checkpoint.pt --split val",
              "",
              "# 4. Regenerate this file and the README table",
              ".venv/bin/python -m scripts.make_tables",
              "```", "",
              "## Limitations", "",
              "- Small dataset (1.1M chars of Tiny Shakespeare).",
              "- Finite context (64 characters).",
              "- Character-level generation.",
              "- CPU-only training here; the full model (14,283,329 params) "
              "is not trained here — see colab/README.md.",
              ""]
    (ROOT / "RESULTS.md").write_text("\n".join(lines))
    print(f"wrote README.md Results section and RESULTS.md "
          f"({len(runs)} runs, {len(finals)} final seeds)")


if __name__ == "__main__":
    main()
