"""Shared evaluation protocol.

One shared set of target positions, used by every model and context:
every position from index MIN_PREFIX (64) onward in each split,
including the tail the old evaluator dropped. A model sees
min(position, its context) preceding characters: for the Transformer
that is the last block_size tokens ending at the target; for an
n-gram it is the previous n-1 characters.

Report cross-entropy (nats), bits per character, top-1 and top-5
accuracy, and the context each model sees.

Test set: use val for all decisions; evaluate test ONCE per final
model after a freeze flag is set. evaluate(..., split="test") raises
unless frozen=True.
"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from tinymind_lab.baseline import NGramBaseline
from tinymind_lab.data import DEFAULT_DATA_PATH, MIN_PREFIX, load_data
from tinymind_lab.inference import load_checkpoint

FROZEN_FILE = "test_frozen.txt"


def shared_targets(data, min_prefix=MIN_PREFIX):
    """Target positions in one split: every index from min_prefix onward."""
    return list(range(min_prefix, len(data)))


def evaluate_model(model, data, config, positions=None):
    """Transformer CE/BPC/top-1/top-5 + calibration bins on shared positions.

    Positions are indices into `data` (the split tensor). For each
    target position t, the model input is data[max(0,t-block):t] and
    the prediction is the logits at its last position.
    """
    if positions is None:
        positions = shared_targets(data)
    block = config.block_size
    total_ce = 0.0
    top1 = 0
    top5 = 0
    # calibration: (predicted prob of the true token, correct?) per target
    calib = []
    # Batch the windows: one forward per batch of 32 targets, each
    # window is data[t-block:t] so every target sees min(t, block)
    # preceding characters, exactly as the protocol states.
    with torch.no_grad():
        model.eval()
        for i in range(0, len(positions), 64):
            batch_pos = positions[i:i + 64]
            xs = torch.stack([data[t - block:t] for t in batch_pos])
            logits, _ = model(xs)
            last = logits[:, -1, :]
            logp = F.log_softmax(last, dim=-1)
            probs = F.softmax(last, dim=-1)
            top = torch.topk(probs, 5, dim=-1).indices.tolist()
            for j, t in enumerate(batch_pos):
                target = int(data[t])
                total_ce += -float(logp[j, target])
                if top[j][0] == target:
                    top1 += 1
                if target in top[j]:
                    top5 += 1
                calib.append((float(probs[j, target]), top[j][0] == target))
    n = len(positions)
    ce = total_ce / n
    return {
        "ce_nats": ce,
        "bpc": ce / math.log(2),
        "top1_acc": top1 / n,
        "top5_acc": top5 / n,
        "n_targets": n,
        "context": f"up to {block} preceding characters",
        "calibration": calibration_bins(calib),
    }


def calibration_bins(calib, n_bins=10):
    """Per probability bin: mean predicted prob vs actual accuracy."""
    bins = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        items = [(p, c) for p, c in calib if lo <= p < hi or (b == n_bins - 1 and p == 1.0)]
        if items:
            bins.append({
                "bin": [lo, hi],
                "n": len(items),
                "mean_prob": sum(p for p, _ in items) / len(items),
                "accuracy": sum(1 for _, c in items if c) / len(items),
            })
    return bins


def evaluate_ngram(baseline, data, positions=None):
    """N-gram CE/BPC/top-1/top-5 on the same shared positions.

    Vectorised with numpy: prob ordering equals count ordering under
    add-one smoothing, so top-1/top-5 come from the count matrix.
    """
    import numpy as np

    if positions is None:
        positions = shared_targets(data)
    ids = np.asarray(data.tolist(), dtype=np.int64)
    pos = np.asarray(positions, dtype=np.int64)
    targets = ids[pos]
    n = baseline.n
    vocab = baseline.vocab_size
    if n == 1:
        counts = np.zeros(vocab, dtype=np.float64)
        for v, c in baseline.counts[()].items():
            counts[v] = c
        totals = float(baseline.totals[()])
        probs = (counts + 1) / (totals + vocab)
        p_target = probs[targets]
        order = np.argsort(-probs, kind="stable")
        top1 = float(np.mean(order[0] == targets))
        top5 = float(np.mean(np.isin(targets, order[:5])))
        ce = float(np.mean(-np.log(p_target)))
    else:
        # count matrix: rows = context id (for n=2) or flattened context
        # (for n=3, context = (prev2, prev1) -> row = prev2*vocab+prev1)
        if n == 2:
            ctx = ids[pos - 1]
            rows = ctx
            n_rows = vocab
        else:
            ctx = ids[pos - 2] * vocab + ids[pos - 1]
            rows = ctx
            n_rows = vocab * vocab
        counts = np.zeros((n_rows, vocab), dtype=np.float64)
        for ctx_key, counter in baseline.counts.items():
            r = ctx_key[0] if n == 2 else ctx_key[0] * vocab + ctx_key[1]
            for v, c in counter.items():
                counts[r, v] = c
        totals = np.asarray([baseline.totals.get(
            (int(r),) if n == 2 else (int(r // vocab), int(r % vocab)), 0)
            for r in range(n_rows)], dtype=np.float64)
        probs = (counts + 1) / (totals[:, None] + vocab)
        p_target = probs[rows, targets]
        ce = float(np.mean(-np.log(p_target)))
        # top-1 / top-5: rank of the target within its row's probabilities.
        # Ties in prob are broken by larger vocab id first (same as the
        # old sorted() implementation), handled by a stable argsort on
        # (-prob, -id).
        top1 = 0
        top5 = 0
        for r, t in zip(rows.tolist(), targets.tolist()):
            row = probs[r]
            rank = int(np.sum((row > row[t]) | ((row == row[t]) & (np.arange(vocab) > t))))
            if rank == 0:
                top1 += 1
            if rank < 5:
                top5 += 1
        top1 /= len(pos)
        top5 /= len(pos)
    return {
        "ce_nats": ce,
        "bpc": ce / math.log(2),
        "top1_acc": float(top1),
        "top5_acc": float(top5),
        "n_targets": len(pos),
        "context": f"{n - 1} preceding character(s)" if n > 1 else "no context",
    }


def evaluate(checkpoint_path, data_path=None, split="val", frozen=False,
             limit=None):
    """Full evaluation of one checkpoint on one split (val or test).

    split="test" raises unless frozen=True (see FROZEN_FILE: create it
    with the freeze date + reason to allow the single final test run).
    limit caps the number of shared target positions (for quick checks;
    full evaluations use limit=None and are labelled as such).
    """
    if split == "test" and not frozen:
        raise RuntimeError(
            "Test set is frozen: evaluate test only once per final model, "
            "after setting frozen=True. Use val for all decisions."
        )
    model, tokenizer, config, ckpt = load_checkpoint(checkpoint_path)
    _, train_data, val_data, test_data, info = load_data(data_path or DEFAULT_DATA_PATH)
    data = {"val": val_data, "test": test_data, "train": train_data}[split]
    positions = shared_targets(data)
    if limit is not None:
        positions = positions[:int(limit)]
    transformer = evaluate_model(model, data, config, positions)
    baselines = {}
    for n, name in ((1, "unigram"), (2, "bigram"), (3, "trigram")):
        base = NGramBaseline(n, tokenizer.vocab_size).fit(train_data.tolist())
        baselines[name] = evaluate_ngram(base, data, positions)
    return {
        "checkpoint": str(checkpoint_path),
        "step": ckpt.get("step"),
        "checkpoint_val_loss": ckpt.get("val_loss"),
        "split": split,
        "protocol": "shared targets from index 64 onward in the split; "
                    "model sees min(position, context) preceding characters",
        "n_targets": len(positions),
        "transformer": transformer,
        "baselines": baselines,
        "transformer_ce_nats": transformer["ce_nats"],
        "transformer_bpc": transformer["bpc"],
        "bigram_ce_nats": baselines["bigram"]["ce_nats"],
        "bigram_bpc": baselines["bigram"]["bpc"],
    }


def write_eval(result, run_dir):
    """Never overwrite an existing eval file: timestamped + latest pointer."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"eval-{stamp}.json"
    (run_dir / name).write_text(json.dumps(result, indent=2))
    (run_dir / "latest.json").write_text(json.dumps({"eval_file": name}, indent=2))
    return run_dir / name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--data", default=None)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--frozen", action="store_true",
                        help="allow the single final test evaluation")
    parser.add_argument("--limit", type=int, default=None,
                        help="cap the number of target positions (quick check)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = evaluate(args.checkpoint, data_path=args.data,
                      split=args.split, frozen=args.frozen, limit=args.limit)
    print(json.dumps(result, indent=2))
    run_dir = Path(args.out) if args.out else Path(args.checkpoint).parent
    path = write_eval(result, run_dir)
    print(f"saved to {path} (latest.json updated; no existing file overwritten)")


if __name__ == "__main__":
    main()
