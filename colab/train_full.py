"""Train the FULL TinyMind model in Google Colab (T4 GPU).

NOT RUN HERE: on this VM the full model benchmarks at 0.068 it/s
(batch 64, context 128), so 3,000 steps would take ~12 hours.
Run this file in Colab instead, then copy the checkpoint back and run
evaluate.py here. See colab/README.md for the exact commands.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tinymind_lab.train import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--out", default="runs/full")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(size="full", out_dir=args.out, steps=args.steps, seed=args.seed,
          run_id=f"full-{args.seed}", label="full model, Colab T4 GPU")


if __name__ == "__main__":
    main()
