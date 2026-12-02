# ARCHITECTURE.md — TinyMind Lab

## Question
How does a tiny language model decide what comes next?

## Pipeline
```
Tiny Shakespeare (1,115,394 chars, 65 symbols)
  -> split by character index (80/10/10 train/val/test, Phase 2)
  -> CharTokenizer, vocabulary built from TRAIN only
  -> windows of block_size, targets shifted by one
  -> TinyMind: token+position embedding
     -> N x Block: LayerNorm -> causal multi-head Attention
        (Q,K,V -> scores/sqrt(head_dim) -> causal mask -> softmax
         -> weights @ V -> join heads -> proj)
        -> LayerNorm -> MLP (GELU)
     -> LayerNorm -> Linear head -> logits -> softmax / temperature
  -> next character (top-k / top-p / temperature sampling)
```

## Modules
- `tinymind_lab/config.py` — ModelConfig + CONFIGS (small/full/smoke)
- `tinymind_lab/model.py` — Attention, Block, TinyMind, count_parameters.
  Attention maths unchanged from the user's v2 code.
- `tinymind_lab/tokenizer.py` — CharTokenizer, readable_label
- `tinymind_lab/data.py` — download, split, load_data, get_batch (seeded)
- `tinymind_lab/train.py` — training loop, warmup+cosine, clip 1.0,
  resumable checkpoints, runs.jsonl, history written after every eval
- `tinymind_lab/evaluate.py` — shared target positions, Transformer vs
  unigram/bigram/trigram, CE/BPC/top-1/top-5, freeze guard for test
- `tinymind_lab/baseline.py` — NGramBaseline (n=1,2,3), add-one smoothing
  (numpy bincount fit)
- `tinymind_lab/inference.py` — save/load_checkpoint (weights_only=True),
  next_token_probs, top-k/top-p sampling, generate_text
- `tinymind_lab/viz.py` — loss plot, PCA plot, calibration plot
- `scripts/export_web.py` — run dir -> web/model.bin + MANIFEST +
  web/run_data.json (single source of truth for front-ends; latest VAL
  eval in `eval`, test eval in `test_eval` if present)
- `scripts/parity.py` — PyTorch logits vs JS logits, docs/parity.json
- `scripts/parity_sampling.py` — top-k/top-p filter parity, docs/parity_sampling.json
- `scripts/ablation.py` — head ablation + fp16 check, results/ablation.json,
  results/fp16.json
- `scripts/make_tables.py` — README/RESULTS tables from results/ files
- `scripts/screenshot.py` — Playwright screenshots of both front-ends
- `app.py` — Streamlit front-end (cached model, 3 pages)
- `web/index.html` + `web/tinymind.js` — repo-side browser front-end,
  loads run_data.json, JS Transformer forward pass

## Final model (Phase 2 result)
- 8 layers, dim 128, 4 heads, context 64, dropout 0, LR 6e-3,
  1,607,233 params, 2000 steps, seeds 42/43/44.
- Val CE (shared protocol) mean 1.4942 ± 0.0069 nats; test CE (seed 42,
  single frozen evaluation) 1.7479 nats / 2.5217 BPC.
- Full model (dim 384, 8 layers, 6 heads, 14,283,329 params) is NOT
  trained here; see colab/README.md.

## Front-ends (same pages)
Prediction Lab, Attention, Training results (with Full model card).
