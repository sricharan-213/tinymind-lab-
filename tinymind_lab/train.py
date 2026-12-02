"""Training: AdamW, warmup + cosine decay, grad clip 1.0, seeded and resumable.

Reproducibility: one seeded torch.Generator drives get_batch, and
estimate_loss uses a fixed set of batches chosen once per run, so two
runs with the same seed produce identical loss histories. A resumable
checkpoint (weights + optimizer + step + RNG state) is saved every
250 steps to resume.pt, and snapshots are saved at steps 0, 100, 500,
2000 and at the best step, for the training scrubber in the front-ends.
Every run appends one line to results/runs.jsonl (append-only).
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch

from tinymind_lab.config import CONFIGS, ModelConfig
from tinymind_lab.data import download_data, fixed_eval_batches, load_data, get_batch
from tinymind_lab.evaluate import evaluate_model, shared_targets
from tinymind_lab.inference import generate_text, save_checkpoint
from tinymind_lab.model import TinyMind, count_parameters
from tinymind_lab.viz import plot_calibration, plot_loss, plot_pca

SNAPSHOT_STEPS = (0, 100, 500, 2000)
RUNS_LOG = Path(__file__).resolve().parent.parent / "results" / "runs.jsonl"


def lr_at(step, config):
    """Linear warmup, then cosine decay to 10% of peak LR."""
    if step < config.warmup_steps:
        return config.lr * (step + 1) / max(1, config.warmup_steps)
    progress = (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return config.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def estimate_loss_fixed(model, fixed_batches):
    """Mean loss over a fixed list of (x, y) batches (deterministic)."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in fixed_batches:
            _, loss = model(x, y)
            total += loss.item()
    model.train()
    return total / len(fixed_batches)


def save_resumable(model, opt, step, gen, config, tokenizer, path):
    """Resumable checkpoint: weights + optimizer + step + RNG state."""
    torch.save({
        "state_dict": model.state_dict(),
        "optimizer": opt.state_dict(),
        "step": int(step),
        "config": config.as_dict(),
        "chars": list(tokenizer.chars),
        "rng_state": torch.get_rng_state(),
        "gen_state": gen.get_state(),
        "val_loss": None,
    }, path)


def train(size="small", out_dir=None, steps=None, data_path=None, run_id=None,
          lr=None, dropout=None, n_layer=None, block_size=None, seed=None,
          resume=None, label=""):
    base = CONFIGS[size]
    config = copy.deepcopy(base)
    if steps is not None:
        config.steps = int(steps)
    if lr is not None:
        config.lr = float(lr)
    if dropout is not None:
        config.dropout = float(dropout)
    if n_layer is not None:
        config.n_layer = int(n_layer)
    if block_size is not None:
        config.block_size = int(block_size)
    if seed is not None:
        config.seed = int(seed)
    out = Path(out_dir) if out_dir else Path("runs") / (run_id or size)
    out.mkdir(parents=True, exist_ok=True)
    (out / "snapshots").mkdir(exist_ok=True)
    torch.manual_seed(config.seed)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if data_path is None:
        data_path = download_data()
    tokenizer, train_data, val_data, test_data, info = load_data(data_path)
    config.vocab_size = tokenizer.vocab_size
    model = TinyMind(config).to(device)
    params = count_parameters(model)
    print(f"parameters: {params}", flush=True)
    print(f"train {info['train_chars']} val {info['val_chars']} "
          f"test {info['test_chars']} chars", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr,
                            weight_decay=config.weight_decay)
    gen = torch.Generator()
    gen.manual_seed(config.seed)
    # Fixed eval batches, chosen once per run (seeded, deterministic).
    n_eval = config.eval_batches
    fixed_train = fixed_eval_batches(train_data, config, n_eval, config.seed + 1000)
    fixed_val = fixed_eval_batches(val_data, config, n_eval, config.seed + 2000)
    history = {"step": [], "train_loss": [], "val_loss": [], "lr": []}
    best_val = float("inf")
    best_step = -1
    start_step = 0
    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        opt.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"]) + 1
        torch.set_rng_state(ckpt["rng_state"])
        gen.set_state(ckpt["gen_state"])
        print(f"resumed from {resume} at step {start_step}", flush=True)
        # Keep the earlier history and best checkpoint: a resumed run
        # must not restart them from zero (a restart once lost a run's
        # history because it was only written at the end).
        hist_path = out / "history.json"
        if hist_path.exists():
            history = json.loads(hist_path.read_text())
        ckpt_path = out / "checkpoint.pt"
        if ckpt_path.exists():
            from tinymind_lab.inference import load_checkpoint as _lc
            _, _, _, _b = _lc(str(ckpt_path))
            best_val = float(_b.get("val_loss", float("inf")))
            best_step = int(_b.get("step", -1))
    start = time.time()
    for step in range(start_step, config.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, config)
        x, y = get_batch(train_data, config, generator=gen)
        logits, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        opt.step()
        if step in SNAPSHOT_STEPS:
            save_checkpoint(model, config, tokenizer, step, float("nan"),
                            out / "snapshots" / f"step-{step:04d}.pt")
        if (step + 1) % 250 == 0 or step == config.steps - 1:
            save_resumable(model, opt, step, gen, config, tokenizer,
                           out / "resume.pt")
        if step % config.eval_every == 0 or step == config.steps - 1:
            tr = estimate_loss_fixed(model, fixed_train)
            va = estimate_loss_fixed(model, fixed_val)
            history["step"].append(step)
            history["train_loss"].append(tr)
            history["val_loss"].append(va)
            history["lr"].append(lr_at(step, config))
            print(step, "train", round(tr, 3), "val", round(va, 3), flush=True)
            # Write history incrementally: a restart must not lose it.
            (out / "history.json").write_text(json.dumps(history, indent=2))
            if va < best_val:
                best_val = va
                best_step = step
                save_checkpoint(model, config, tokenizer, step, va,
                                out / "checkpoint.pt")
    elapsed = time.time() - start
    # Save a snapshot of the best step too, for the training scrubber.
    if best_step >= 0 and best_step not in SNAPSHOT_STEPS:
        save_checkpoint(model, config, tokenizer, best_step, best_val,
                        out / "snapshots" / f"step-{best_step:04d}.pt")
    # Best checkpoint is the model that will be evaluated; reload it so
    # samples/plots come from the best model, not the last step.
    if (out / "checkpoint.pt").exists():
        from tinymind_lab.inference import load_checkpoint
        model, tokenizer, config, _ = load_checkpoint(out / "checkpoint.pt")
    model.eval()
    prompt = "First Citizen:"
    samples = {}
    for temp in (0.5, 1.2):
        samples[str(temp)] = generate_text(
            model, tokenizer, prompt, 200, temperature=temp, seed=123)
    (out / "samples.txt").write_text(
        f"Prompt: {prompt!r}\n\nTemperature 0.5 (200 new characters):\n"
        f"{samples['0.5']}\n\nTemperature 1.2 (200 new characters):\n"
        f"{samples['1.2']}\n")
    (out / "config.json").write_text(json.dumps(
        {**config.as_dict(), "size": size, "params": params,
         "device": device, "seed": config.seed, "label": label}, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    (out / "dataset.json").write_text(json.dumps(
        {k: v for k, v in info.items() if k != "chars"}, indent=2))
    run = {
        "run_id": run_id or f"{size}-{config.seed}",
        "size": size,
        "label": label,
        "params": params,
        "steps": config.steps,
        "best_step": best_step,
        "best_val_loss": best_val,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "device": device,
        "seed": config.seed,
        "lr": config.lr,
        "dropout": config.dropout,
        "n_layer": config.n_layer,
        "block_size": config.block_size,
        "training_seconds": round(elapsed, 1),
        "is_smoke_test": size == "smoke",
        "out_dir": str(out),
    }
    (out / "run.json").write_text(json.dumps(run, indent=2))
    RUNS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(RUNS_LOG, "a") as f:
        f.write(json.dumps(run) + "\n")
    plot_loss(history, out / "loss.png")
    plot_pca(model.token_embed.weight, tokenizer.chars, out / "pca.png")
    print(json.dumps(run, indent=2))
    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=list(CONFIGS), default="small")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--n-layer", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    train(size=args.size, out_dir=args.out, steps=args.steps,
          data_path=args.data, run_id=args.run_id, lr=args.lr,
          dropout=args.dropout, n_layer=args.n_layer,
          block_size=args.block_size, seed=args.seed, resume=args.resume,
          label=args.label)


if __name__ == "__main__":
    main()
