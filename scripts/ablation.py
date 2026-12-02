"""Head ablation + fp16 export check for the best model.

Head ablation: on a copy of the model, zero one head at a time by
zeroing its columns of the attention output projection (proj.weight),
then measure val loss on the same fixed evaluation batches. The
reported number is the val-loss INCREASE (a measurement, not an
explanation): a head whose removal hurts more mattered more for val
loss under this protocol.

fp16: cast the checkpoint to half precision, save it, and measure
its size and val loss on the same fixed batches.

Usage: python -m scripts.ablation runs/final-s42
Writes results/ablation.json and results/fp16.json.
"""
import argparse
import copy
import json
from pathlib import Path

import torch

from tinymind_lab.data import fixed_eval_batches, load_data
from tinymind_lab.inference import load_checkpoint
from tinymind_lab.train import estimate_loss_fixed


def val_loss_fixed(model, config, batches):
    return estimate_loss_fixed(model, batches)


def ablate_heads(model, config, batches):
    """Zero each head's proj columns, return val-loss increase per head."""
    base = val_loss_fixed(model, config, batches)
    head_dim = config.dim // config.n_head
    results = []
    for layer in range(config.n_layer):
        for head in range(config.n_head):
            m = copy.deepcopy(model)
            proj = m.blocks[layer].attn.proj.weight.data
            proj[:, head * head_dim:(head + 1) * head_dim] = 0.0
            loss = val_loss_fixed(m, config, batches)
            results.append({
                "layer": layer,
                "head": head,
                "val_loss": loss,
                "val_loss_increase": loss - base,
            })
    return base, results


def fp16_check(checkpoint_path, config, batches):
    model, tokenizer, _, ckpt = load_checkpoint(checkpoint_path)
    base = val_loss_fixed(model, config, batches)
    m16 = copy.deepcopy(model).half()
    loss16 = val_loss_fixed(m16, config, batches)
    out = Path(checkpoint_path).parent / "checkpoint-fp16.pt"
    torch.save({"state_dict": {k: v.half() for k, v in model.state_dict().items()},
                "config": ckpt.get("config"), "step": ckpt.get("step"),
                "val_loss": ckpt.get("val_loss"), "params": ckpt.get("params")},
               out)
    return {
        "fp32_size_bytes": Path(checkpoint_path).stat().st_size,
        "fp16_size_bytes": out.stat().st_size,
        "fp32_val_loss_fixed_batches": base,
        "fp16_val_loss_fixed_batches": loss16,
        "val_loss_increase": loss16 - base,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--eval-batches", type=int, default=8)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    torch.set_num_threads(2)
    model, tokenizer, config, ckpt = load_checkpoint(run_dir / "checkpoint.pt")
    _, _, val_data, _, _ = load_data()
    batches = fixed_eval_batches(val_data, config, args.eval_batches, seed=42)
    base, heads = ablate_heads(model, config, batches)
    ablation = {
        "run_dir": str(run_dir),
        "base_val_loss_fixed_batches": base,
        "n_eval_batches": args.eval_batches,
        "heads": heads,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/ablation.json").write_text(json.dumps(ablation, indent=2))
    fp = fp16_check(run_dir / "checkpoint.pt", config, batches)
    fp["run_dir"] = str(run_dir)
    Path("results/fp16.json").write_text(json.dumps(fp, indent=2))
    print(json.dumps({"ablation": ablation, "fp16": fp}, indent=2))


if __name__ == "__main__":
    main()
