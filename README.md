# TinyMind Lab

[![tests](https://github.com/sricharan-213/tinymind-lab-/actions/workflows/tests.yml/badge.svg)](https://github.com/sricharan-213/tinymind-lab-/actions/workflows/tests.yml)

**Live demo:** https://sricharan-213.github.io/tinymind-lab-/

**How does a tiny language model decide what comes next?**

TinyMind Lab is a character-level GPT-style language model, built from
scratch in PyTorch, trained on Tiny Shakespeare, with a live,
interactive lab to watch it predict one character at a time.

## What the live lab shows

- **Prediction Lab** — live forward pass: Embed → Attend → Transform → Predict → Sample, with Top-5 next-character bars, temperature / top-k / top-p / greedy, and auto-generate.
- **Attention** — heatmap for all 8 layers × 4 heads, position inspector, and Kill-a-Head: disabling Layer 0 Head 1 raises validation loss 1.4942 → 3.0175. All other heads change it by ≤ 0.04.
- **Training Results** — loss curve (4.26 → 1.52), baseline comparison, test evaluation, PyTorch vs JS parity (max logit diff 6.47e-06 over 20 prompts), and fp16 (6.6 MB → 3.3 MB, no loss change).
- **Ask My Notes** — RAG-style search over AIML / CN notes, with the source paragraph shown.

![Prediction Lab — prompt "First Citizen:", top-5 next characters](docs/shots/web-prediction.png)

![Attention — 8 layers × 4 heads heatmap](docs/shots/web-attention.png)

![Training results — loss curve and results table](docs/shots/web-training.png)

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

> **Why three val numbers?** They are three different, named measurements for seed 42, not three versions of one number:
> - **1.5171** — val loss on fixed batches at step 1999, the last training step.
> - **1.4865** — shared-protocol full-val cross-entropy for seed 42 (every val position from index 64 onward).
> - **1.4942** — mean shared-protocol val CE across seeds 42, 43 and 44 (1.4865 / 1.4996 / 1.4966). This mean is also the baseline used for the Kill-a-Head ablation.

## Run the live lab locally

No training needed for this — it is a static site:

```bash
git clone https://github.com/sricharan-213/tinymind-lab-
cd tinymind-lab-
python3 -m http.server 8000
# open http://localhost:8000
```

Or open `index.html` directly in a browser. The weights are in
`weights/part-*.js` (split into 8 parts so the page loads from GitHub Pages).

## Architecture

```
prompt "First Citizen:"
  -> CharTokenizer (65 chars)          tinymind_lab/tokenizer.py
  -> token embedding + position embedding
  -> 8 x Block: LayerNorm -> causal multi-head Attention -> LayerNorm -> MLP
        Attention: Q, K, V -> scores / sqrt(head_dim) -> causal mask
                   -> softmax -> weights @ V -> join heads -> proj
  -> LayerNorm -> Linear head -> logits -> softmax / temperature
  -> next character (top-5 chart, or sampled)

The final model has 8 layers (1,607,233 parameters); the Phase 1
reference model had 4 layers (816,193 parameters).
```

Training, evaluation, inference, and the app are separate modules
and share the same tokenizer and prediction logic
(`tinymind_lab/inference.py`).

## Setup — train it yourself

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
```

## Run it — training

```bash
# 1. Prepare data (Tiny Shakespeare, 1,115,394 chars, 80/10/10 split)
.venv/bin/python -c "from tinymind_lab.data import download_data; download_data()"

# 2. Quick smoke test (50 steps, labelled as a smoke test)
.venv/bin/python -m tinymind_lab.train --size smoke --out runs/smoke

# 3. Train the final model (2000 steps, 8 layers, LR 6e-3, dropout 0)
.venv/bin/python -m tinymind_lab.train --size small --steps 2000 --lr 0.006 --dropout 0.0 --n-layer 8 --seed 42 --out runs/final-s42

# 4. Evaluate a checkpoint (Transformer vs unigram/bigram/trigram, same val positions)
.venv/bin/python -m tinymind_lab.evaluate runs/final-s42/checkpoint.pt --split val

# 5. Launch the Streamlit demo
.venv/bin/streamlit run app.py
```

The full model (dim 384, 8 layers, 6 heads, 3000 steps, 14,283,329
parameters, computed not trained) is too slow on this CPU (0.068 it/s,
about 12 hours for 3000 steps). Train it in Colab instead — see
`colab/README.md` for the exact commands. Do not run it here.

Checkpoints are not in this repo (see `.gitignore`). Training creates
`runs/<run-id>/checkpoint.pt` locally; the live lab uses the exported
JavaScript weights in `weights/`.

## Results

| Run | Params | Steps | Train loss | Val loss | Transformer CE / BPC | Trigram CE / BPC | Top-1 / Top-5 | Val targets | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| phase2-ref | 816,193 | 500 | 2.1221 | 2.1729 | 2.1935 / 3.1645 | 2.0512 / 2.9593 | 0.357 / 0.714 | 111,475 | 179 s (CPU) |
| screen-lr3e-3 | 816,193 | 600 | 1.7565 | 1.8651 | not evaluated | not evaluated | - | - | 229 s (CPU) |
| screen-lr3e-4 | 816,193 | 600 | 2.3849 | 2.4340 | not evaluated | not evaluated | - | - | 202 s (CPU) |
| screen-drop0 | 816,193 | 600 | 1.6969 | 1.8114 | not evaluated | not evaluated | - | - | 153 s (CPU) |
| screen-drop02 | 816,193 | 600 | 1.8215 | 1.9148 | not evaluated | not evaluated | - | - | 202 s (CPU) |
| screen-layers2 | 420,673 | 600 | 1.7722 | 1.8750 | not evaluated | not evaluated | - | - | 80 s (CPU) |
| screen-layers6 | 1,211,713 | 600 | 1.6609 | 1.7771 | not evaluated | not evaluated | - | - | 225 s (CPU) |
| screen-ctx128 | 824,385 | 600 | 1.7145 | 1.7997 | not evaluated | not evaluated | - | - | 331 s (CPU) |
| screen-layers8 | 1,607,233 | 600 | 1.6423 | 1.7637 | not evaluated | not evaluated | - | - | 294 s (CPU) |
| screen-l6ctx128 | 1,219,905 | 600 | 1.6884 | 1.7801 | not evaluated | not evaluated | - | - | 485 s (CPU) |
| screen-lr6e-3 | 1,211,713 | 600 | 1.6045 | 1.7315 | not evaluated | not evaluated | - | - | 222 s (CPU) |
| screen-lr1e-2 | 1,211,713 | 600 | 1.6355 | 1.7591 | not evaluated | not evaluated | - | - | 202 s (CPU) |
| screen-l8lr6e-3 | 1,607,233 | 600 | 1.5917 | 1.7196 | not evaluated | not evaluated | - | - | 289 s (CPU) |
| final-s42 | 1,607,233 | 2000 | 1.3226 | 1.5171 | 1.4865 / 2.1446 | 2.0512 / 2.9593 | 0.554 / 0.848 | 111,475 | 957 s (CPU) |
| final-s43 | 1,607,233 | 2000 | 1.3193 | 1.5501 | 1.4996 / 2.1635 | 2.0512 / 2.9593 | 0.554 / 0.847 | 111,475 | 968 s (CPU) |
| final-s44 | 1,607,233 | 2000 | 1.3253 | 1.5322 | 1.4966 / 2.1591 | 2.0512 / 2.9593 | 0.552 / 0.847 | 111,475 | 965 s (CPU) |
| phase1-small (old protocol: 90/10 split, random batches) | 816,193 | 500 | 1.9378 | 2.0098 | 2.0196 / 2.9137 | 2.4819 / 3.5806 | - | 111,488 | 202 s (CPU) |
| full | 14,283,329 (computed, not trained) | 3000 | _not run here_ | _not run here_ | _not run here_ | _not run here_ | _not run here_ | _not run here_ | _not run here_ |

Final model (8 layers, LR 6e-3, dropout 0, context 64, 2000 steps, seeds 42/43/44): val loss mean 1.5331 ± 0.0165 nats (fixed eval batches). Shared-protocol full-val evaluation: see RESULTS.md for per-seed CE/BPC/top-1/top-5 against unigram/bigram/trigram.

Browser parity (PyTorch vs JS logits, 20 fixed prompts): max abs logit diff 6.47e-06 (`docs/parity.json`). Top-k/top-p filtering parity: max abs diff 0.0 across 8 cases (`docs/parity_sampling.json`).

Loss is mean cross-entropy in nats on validation; BPC is CE / ln 2. Lower is better for both. The final Transformer sees up to 64 preceding characters; the trigram baseline sees 2. Evaluation uses the shared target positions (every position from index 64 onward in the val split). Full run metadata is in `runs/final-s42/` (`config.json`, `history.json`, `eval-*.json`, `samples.txt`).

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

17 tests: tokenizer round-tripping, causal masking (changing a later
input character leaves earlier logits unchanged in eval mode),
checkpoint reloading (reloading preserves logits for a fixed prompt),
a golden-output attention test (fixed seed and input, stored logits in
`tests/golden_logits.json`),
split boundaries, seeded batch target shift, train-only vocabulary,
hand-computed unigram/bigram/trigram, the shared-protocol evaluator
against a per-position computation, same-seed determinism, the test
freeze guard, temperature handling, top-k/top-p filtering, attention
layer selection, and deterministic fixed eval batches.

Tests also run on every push via GitHub Actions (`.github/workflows/tests.yml`).

## Files

- `index.html` + `weights/part-*.js` — the live lab (weights split into 8 parts so the page loads from GitHub Pages)
- `tinymind_lab/` — model, training, evaluation, inference, tokenizer
- `scripts/` — ablation, parity, tables, export to web
- `tests/` — 17 pytest tests, including the golden-output test
- `colab/` — train the full model on a Colab GPU
- `RESULTS.md` — full results, baselines, ablation, parity
- `run_data.json`, `MANIFEST.json` — final run data and tensor manifest for `runs/final-s42/checkpoint.pt`
- `docs/shots/` — screenshots of the live lab

## Honest limits

This is a 1.6M-parameter character model on 1.1M characters of Shakespeare. It is not ChatGPT: it cannot answer general questions, it has a 64-character context, and it was never instruction-tuned. The lab shows what a tiny model really learns — and where it stops.

## Limitations

- **Small dataset.** Tiny Shakespeare is about 1.1 million
  characters, so the model learns Shakespeare-style surface patterns,
  not general language.
- **Finite context.** The model only ever sees the last `block_size`
  characters (64 for small, 128 for full). Longer prompts are
  truncated, and the app shows which part it sees.
- **Character-level generation.** It predicts one character at a
  time, so text can be misspelled or incoherent, especially at high
  temperature or after few training steps.
- Attention weights are a weight inside the model, not proof of why
  it chose a character.

## License

MIT — see [LICENSE](LICENSE).
