# TinyMind Lab — Results

All numbers below come from finished, logged runs. Sources are named per table.

## Evaluation protocol

- Split: 80/10/10 by character index (train 892,315 / val 111,539 / test 111,540 chars). Vocabulary built from the train portion only (65 symbols, unchanged from Phase 1).
- Shared targets: every position from index 64 onward in each split. A model sees min(position, its context) preceding characters, so models with different contexts are scored on identical targets. The tail is included.
- Val is used for all decisions. Test is evaluated once per final model after the freeze flag is set.
- Metrics: cross-entropy (nats), bits per character (CE / ln 2), top-1 and top-5 accuracy.

## Final model (seeds 42, 43, 44)

| Seed | Params | Context | Val loss (fixed batches) | Val CE (shared) | Val BPC | Top-1 | Top-5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 1,607,233 | 64 | 1.5171 | 1.4865 | 2.1446 | 0.554 | 0.848 |
| 43 | 1,607,233 | 64 | 1.5501 | 1.4996 | 2.1635 | 0.554 | 0.847 |
| 44 | 1,607,233 | 64 | 1.5322 | 1.4966 | 2.1591 | 0.552 | 0.847 |

Mean val loss (fixed batches): 1.5331 ± 0.0165 nats (seeds 42, 43, 44).
Mean val CE (shared protocol): 1.4942 ± 0.0069 nats.

## Test (single frozen evaluation, best seed 42)

| Model | CE (nats) | BPC | Top-1 | Top-5 | Targets |
| --- | --- | --- | --- | --- | --- |
| transformer (seed 42) | 1.7479 | 2.5217 | 0.510 | 0.821 | 111,476 |
| unigram | 3.3476 | 4.8296 | 0.149 | 0.398 | 111,476 |
| bigram | 2.5031 | 3.6112 | 0.265 | 0.653 | 111,476 |
| trigram | 2.1471 | 3.0977 | 0.373 | 0.741 | 111,476 |

Note: test CE (1.7479) is higher than val CE (1.4865) for the same seed. The test split is the last 10% of Tiny Shakespeare, a different stretch of text from the val split, so this is a harder, unseen portion — not a training failure. The test set was evaluated exactly once, after the freeze (test_frozen.txt).

## Baselines (best seed 42, same val targets)

| Model | CE (nats) | BPC | Top-1 | Top-5 | Context |
| --- | --- | --- | --- | --- | --- | --- |
| unigram | 3.3074 | 4.7716 | 0.153 | 0.406 | no context |
| bigram | 2.4959 | 3.6009 | 0.261 | 0.651 | 1 preceding character(s) |
| trigram | 2.0512 | 2.9593 | 0.387 | 0.763 | 2 preceding character(s) |
| transformer (seed 42) | 1.4865 | 2.1446 | 0.554 | 0.848 | up to 64 chars |

## Screening (600 steps each, val loss on fixed batches)

| Experiment | Val loss |
| --- | --- |
| screening LR 3e-3, 600 steps | 1.8651 |
| screening LR 3e-4, 600 steps | 2.4340 |
| screening dropout 0, LR 3e-3, 600 steps | 1.8114 |
| screening dropout 0.2, LR 3e-3, 600 steps | 1.9148 |
| screening 2 layers, LR 3e-3, dropout 0, 600 steps | 1.8750 |
| screening 6 layers, LR 3e-3, dropout 0, 600 steps | 1.7771 |
| screening context 128, LR 3e-3, dropout 0, 600 steps | 1.7997 |
| screening 8 layers, LR 3e-3, dropout 0, 600 steps | 1.7637 |
| screening 6 layers ctx128, LR 3e-3, dropout 0, 600 steps | 1.7801 |
| screening LR 6e-3, 6 layers, dropout 0, 600 steps | 1.7315 |
| screening LR 1e-2, 6 layers, dropout 0, 600 steps | 1.7591 |
| screening 8 layers LR 6e-3, dropout 0, 600 steps | 1.7196 |

## Parity

- PyTorch vs JS logits (20 fixed prompts, incl. one longer than context): max abs diff 6.47e-06 (`docs/parity.json`, torch 2.15.0+cpu, node v24.22.1).
- Top-k/top-p filtering parity: max abs diff 0.0 across 8 cases (`docs/parity_sampling.json`).

## Head ablation (best final model, fixed eval batches)

Base val loss: 1.4942. Val-loss increase when one head is zeroed:

| Layer | Head | Val-loss increase |
| --- | --- | --- |
| 0 | 1 | 1.5233 |
| 0 | 3 | 0.6500 |
| 1 | 1 | 0.0402 |
| 1 | 2 | 0.0264 |
| 1 | 0 | 0.0198 |
| 2 | 2 | 0.0194 |
| 0 | 2 | 0.0181 |
| 2 | 1 | 0.0065 |
| 6 | 3 | 0.0047 |
| 3 | 1 | 0.0045 |
| 0 | 0 | 0.0037 |
| 1 | 3 | 0.0034 |
| 3 | 3 | 0.0027 |
| 3 | 0 | 0.0027 |
| 2 | 3 | 0.0025 |
| 5 | 2 | 0.0021 |
| 2 | 0 | 0.0018 |
| 4 | 3 | 0.0017 |
| 4 | 1 | 0.0016 |
| 5 | 1 | 0.0015 |
| 4 | 0 | 0.0015 |
| 6 | 1 | 0.0014 |
| 5 | 0 | 0.0013 |
| 6 | 0 | 0.0009 |
| 3 | 2 | 0.0009 |
| 7 | 2 | 0.0007 |
| 4 | 2 | -0.0001 |
| 7 | 1 | -0.0001 |
| 7 | 3 | -0.0002 |
| 6 | 2 | -0.0002 |
| 5 | 3 | -0.0004 |
| 7 | 0 | -0.0013 |

## fp16 export

- fp32 size: 6,598,975 bytes; fp16 size: 3,314,307 bytes.
- Val loss (fixed batches): fp32 1.4942, fp16 1.4937 (increase -0.0006).

## Reproduce

```bash
# 1. Data (Tiny Shakespeare, sha256 in dataset.json)
.venv/bin/python -c "from tinymind_lab.data import download_data; download_data()"

# 2. Final model, seed 42 (about 16 min on this CPU)
.venv/bin/python -m tinymind_lab.train --size small --steps 2000 --lr 0.006 --dropout 0.0 --n-layer 8 --seed 42 --out runs/final-s42

# 3. Evaluate (shared protocol, val split)
.venv/bin/python -m tinymind_lab.evaluate runs/final-s42/checkpoint.pt --split val

# 4. Regenerate this file and the README table
.venv/bin/python -m scripts.make_tables
```

## Limitations

- Small dataset (1.1M chars of Tiny Shakespeare).
- Finite context (64 characters).
- Character-level generation.
- CPU-only training here; the full model (14,283,329 params) is not trained here — see colab/README.md.
