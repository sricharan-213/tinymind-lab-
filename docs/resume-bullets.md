# Resume bullets — TinyMind Lab

Grounded only in the implementation and the runs actually completed
on CPU in this repo (Phase 2: `runs/final-s42`, `runs/final-s43`,
`runs/final-s44`; see `RESULTS.md` for the full tables).

- Built TinyMind Lab, a character-level GPT-style language model in
  PyTorch (1,607,233 parameters: dim 128, 8 layers, 4 heads, causal
  multi-head self-attention, dropout 0), trained from scratch on
  Tiny Shakespeare (1.1M characters, 80/10/10 train/val/test split,
  vocabulary built from the train portion only); the final config
  (LR 6e-3, warmup + cosine decay, gradient clipping 1.0) was chosen
  by a one-factor-at-a-time experiment loop over learning rate,
  dropout, layers and context, then trained for 2,000 steps with
  three seeds: validation cross-entropy 1.5171 / 1.5501 / 1.5322 nats
  (mean 1.5331 ± 0.0165), about 16 minutes per seed on CPU.

- Built a Streamlit Prediction Lab and a browser demo around the
  trained checkpoint (live top-5 next-character probabilities,
  temperature / top-k / top-p sampling, one-character generation,
  attention heatmaps) and evaluated it on a shared protocol (every
  validation position from index 64 onward, 111,475 targets) against
  add-one smoothed unigram, bigram and trigram baselines fitted on
  the train portion only: Transformer 1.4865 nats / 2.1446 bits per
  character (top-1 0.554, top-5 0.848) vs trigram 2.0512 nats /
  2.9593 bits per character; on a single frozen test evaluation the
  same checkpoint scored 1.7479 nats / 2.5217 bits per character.
  The browser demo runs the same weights in JavaScript; PyTorch vs
  JS logits agree to a max abs difference of 6.47e-06 over 20 fixed
  prompts.

## Phase 1 (superseded reference run, old protocol)

- Phase 1 small run (4 layers, 816,193 parameters, 500 steps,
  90/10 split): 1.94 train / 2.01 validation cross-entropy in
  202 seconds on CPU; Transformer 2.02 nats / 2.91 bits per
  character vs bigram 2.48 nats / 3.58 bits per character on
  111,488 validation positions. Kept in
  `results/baseline_before.json` as the Phase 1 reference.
