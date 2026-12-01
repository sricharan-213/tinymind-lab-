# TinyMind Lab

A tiny character-level language model, built from scratch in PyTorch — and a live, interactive lab that shows exactly how it works.

**Live demo:** https://sricharan-213.github.io/tinymind-lab-/

## The model

| | |
|---|---|
| Parameters | 1,607,233 |
| Architecture | Transformer, dim 128, 8 layers, 4 heads, context 64 |
| Vocab | 65 characters |
| Training data | Tiny Shakespeare, 1,115,394 chars (80/10/10 split) |
| Training | 2,000 steps, LR 6e-3, AdamW, batch 32, seed 42 |
| Validation loss | 1.4865 nats / 2.1446 BPC, Top-1 0.554, Top-5 0.848 |
| Test loss | 1.7479 nats / 2.5217 BPC, Top-1 0.510, Top-5 0.821 |

Baselines (validation): Unigram 3.3074, Bigram 2.4959, Trigram 2.0512 nats.

## What the live lab shows

- **Prediction Lab** — live forward pass: Embed → Attend → Transform → Predict → Sample, with Top-5 next-character bars, temperature / top-k / top-p / greedy, and auto-generate.
- **Attention** — heatmap for all 8 layers × 4 heads, position inspector, and Kill-a-Head: disabling Layer 0 Head 1 raises validation loss 1.4942 → 3.0175. All other heads change it by ≤ 0.04.
- **Training Results** — loss curve (4.26 → 1.52), baseline comparison, test evaluation, PyTorch vs JS parity (max logit diff 6.47e-06 over 20 prompts), and fp16 (6.6 MB → 3.3 MB, no loss change).
- **Ask My Notes** — RAG-style search over AIML / CN notes, with the source paragraph shown.

## Honest limits

This is a 1.6M-parameter character model on 1.1M characters of Shakespeare. It is not ChatGPT: it cannot answer general questions, it has a 64-character context, and it was never instruction-tuned. The lab shows what a tiny model really learns — and where it stops.

## Files

- `index.html` + `weights/part-*.js` — the live lab (weights split into 8 parts so the page loads from GitHub Pages)
- `RESULTS.md` — full results, baselines, ablation, parity
- `run_data.json`, `MANIFEST.json` — final run data and tensor manifest for `runs/final-s42/checkpoint.pt`

## Run the model yourself

See `RESULTS.md` for the Colab training script and the PyTorch / JS parity check. 17 tests pass.
