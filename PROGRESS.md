# PROGRESS.md — TinyMind Lab Phase 2

## Subscription / budget
- Subscription check 29 Nov 2026 (`subscription-status status`): user has no
  subscription; usage 14% of free weekly limit, resets Dec 3 10:20 IST;
  additional tokens 0% used (1B left). Caps are NOT tight; 4-hour compute
  budget stands unchanged.
- Compute used so far: 0 min training (only tests + spot checks).

## Milestone 1 — Safety (done)
- `git init -b phase2` (local only, no remote, no push).
- `backups/phase1/`: copy of `runs/` + `MANIFEST.txt` with md5 sums.
  Phase 1 small checkpoint md5 `38f94d37225baa1eff4c8aacd2c052d2`, unchanged.
- Golden attention test added: `tests/test_golden.py` + `tests/golden_logits.pt`
  (seed 0, input [1..8], logits shape [1,8,10]). 5 tests pass.
- Phase 1 numbers recorded in `results/baseline_before.json` from
  `runs/small/run.json` + `eval.json` (train 1.9378, val 2.0098,
  Transformer 2.0196 nats / 2.9137 BPC, bigram 2.4819 / 3.5806).

## Milestone 2 — Integrity fixes (done)
- weights_only=True loads the Phase 1 checkpoint with identical logits
  (top-5 newline 0.8652); no migration needed.
- `scripts/export_web.py` (parameters only — the causal-mask buffers
  were excluded after the first export counted 832,577 instead of
  816,193), `web/tinymind.js` (JS forward pass), `web/index.html`
  (Prediction Lab / Attention / Training results, live typing, top-k/top-p).
- Parity script: 20 fixed prompts, PyTorch vs JS. Phase 1 checkpoint:
  **max abs logit diff 3.27e-06** (docs/parity.json). The "<0.001" claim
  is now proven for Phase 1.
- `app.py`: st.cache_resource, 3 pages matching the browser page,
  top-k/top-p controls, top-5 labels at 4 decimals, Full model card,
  training scrubber over snapshots.
- Benchmarks (30 s each): small ctx64 3.485 it/s, ctx128 1.560 it/s,
  ctx256 0.477 it/s (skipped), full b64 ctx128 0.068 it/s
  (3,000 steps ~12 h — NOT trained here; colab/train_full.py written).
- Colab full-model script + README, GitHub Actions tests workflow.

## Milestone 3 — New protocol + reference retrain (done)
- 80/10/10 split (train 892,315 / val 111,539 / test 111,540), vocab from
  train only (all 65 chars, mapping unchanged), sha256 recorded.
- Shared evaluation protocol: targets from index 64 onward, model sees
  min(position, context); unigram/bigram/trigram baselines; top-1/top-5;
  calibration bins; test freeze guard (raises unless frozen=True).
- 17 tests pass (golden, split, batch shift, n-gram hand-computed,
  evaluator, determinism, freeze guard, temperature, top-k/top-p,
  attention layer selection, fixed eval batches).
- Reference retrain `runs/phase2-ref` (500 steps, seed 42, warmup+cosine,
  clip 1.0, seeded batches, fixed eval batches): **179.4 s, train 2.122,
  val 2.173** — worse than Phase 1 (2.010). Likely causes: 11% less
  train data (80% vs 90%) and cosine decay to 0.1x LR. The experiment
  loop must beat this; Phase 1 remains the reference in
  results/baseline_before.json.
- Shared-protocol evaluation of phase2-ref is running in the background.

## Milestone 4 — Experiment loop (done, winner chosen)
- Screening table (600 steps, val loss on fixed batches):
  - LR (4 layers, dropout 0.1, ctx 64): 3e-4 → 2.4340, 1e-3 → 2.1729,
    3e-3 → 1.8651.
  - Dropout (LR 3e-3, 4 layers, ctx 64): 0 → **1.8114**, 0.1 → 1.8651,
    0.2 → 1.9148.
  - Layers (LR 3e-3, dropout 0, ctx 64): 2 → 1.8750, 4 → 1.8114,
    6 → 1.7771, 8 → 1.7637.
  - Context (LR 3e-3, dropout 0, 4 layers): 64 → 1.8114, 128 → 1.7997.
  - LR (6 layers, dropout 0, ctx 64): 6e-3 → **1.7315**, 1e-2 → 1.7591.
  - 6 layers + ctx 128 (LR 3e-3): 1.7801 — no gain over ctx 64.
  - 8 layers + LR 6e-3 (dropout 0, ctx 64): **1.7196** — best screen.
- Winner: **8 layers, LR 6e-3, dropout 0, ctx 64, dim 128,
  1,607,233 params**. Fully training it at 2,000 steps with seeds
  42, 43, 44 (runs/final-s42/43/44) — running in the background.
- Evaluator bug found and fixed: evaluate_model stepped by 64 but
  sliced 32 positions per batch, halving CE (1.09 vs true 2.16);
  regression test added. N-gram fit vectorised with numpy bincount
  (full val eval took ~11 min before; fit was the bottleneck).

## Milestone 5 — Final model (done)
- Final config: 8 layers, LR 6e-3, dropout 0, ctx 64, dim 128,
  1,607,233 params, 2000 steps. Fixed-batch val loss:
  seed 42 → **1.5171**, seed 43 → 1.5501, seed 44 → 1.5322;
  mean **1.5331 ± 0.0165** nats.
- Shared-protocol full val (111,475 targets): seed 42 CE 1.4865 /
  BPC 2.1446 / top-1 0.5544 / top-5 0.8484; seed 43 CE 1.4996 /
  BPC 2.1635 / top-1 0.5542 / top-5 0.8465; seed 44 CE 1.4966 /
  BPC 2.1591 / top-1 0.5521 / top-5 0.8470.
  Val CE mean **1.4942 ± 0.0069** nats.
- Baselines on the same val targets: unigram 3.3074, bigram 2.4959,
  trigram 2.0512 nats. The final model beats trigram by 0.56 nats.
- Test frozen 29 Nov 2026 (test_frozen.txt): single test eval on
  the best seed (42) is running in the background.
- Determinism: the re-run of seed 42 after the restart reproduced
  the interrupted run's losses exactly at every polled step
  (e.g. step 50: 2.535/2.575; step 1050: 1.482/1.635).
- Top-k/top-p parity: max abs diff 0.0 across 8 cases
  (docs/parity_sampling.json). Note: Python draws use
  torch.Generator, JS draws use an LCG — the filter logic is
  identical, the draws are not cross-language identical.

## Milestone 6 — Test evaluation (done)
- Single frozen test evaluation on best seed 42 (test_frozen.txt,
  29 Nov 2026): Transformer **1.7479 nats / 2.5217 BPC, top-1 0.5100,
  top-5 0.8212** on 111,476 test targets; unigram 3.3476, bigram
  2.5031, trigram 2.1471. Test CE is higher than val CE (1.4865) —
  the test split is the last 10% of Tiny Shakespeare, a different
  stretch of text; reported as-is, not tuned against.
- Test set was evaluated exactly once. A service restart killed the
  first test-eval attempt 2 minutes in (no file written); it was
  relaunched, so the "once" rule still holds (one completed file).

## Milestone 7 — Ablation + fp16 (done)
- Head ablation on final-s42 (fixed eval batches, base val 1.4942):
  layer 0 head 1 is by far the most important (+1.5233 val loss when
  zeroed), then layer 0 head 3 (+0.65); all other heads +0.04 or
  less; three heads are ~0 or slightly negative (noise-level).
  Results in results/ablation.json.
- fp16 export: 6,598,975 → 3,314,307 bytes (halved); val loss
  1.4942 → 1.4937 (change -0.0006, noise). results/fp16.json.

## Milestone 8 — Front-ends (done)
- Re-exported from final-s42 (1,607,233 params); parity re-run:
  max abs logit diff **6.47e-06** over 20 prompts (docs/parity.json).
- Screenshot review found and fixed three real bugs: (1) the repo
  browser page failed to load the model — `new Float32Array(buf,
  offset, n*4)` passed a byte count as an element count
  (web/index.html); (2) the Training results page showed test
  numbers under a "Val" header after the test eval — export and
  both front-ends now prefer the latest VAL eval and show test
  separately; (3) Streamlit defaulted to the phase2-ref checkpoint
  instead of final-s42. Also fixed a clipped y-axis label on the
  Streamlit attention heatmap (tight-bbox image render, label
  dropped — the page text explains rows/columns).
- 6 screenshots in docs/shots/ (both front-ends, all 3 pages at
  1440x800); README screenshot updated to the final checkpoint.

## Milestone 9-11 — Docs, tables, red-team (done)
- make_tables.py regenerates README Results + RESULTS.md from
  results/runs.jsonl, eval files, parity, ablation, fp16; Phase 1
  reference row included (labeled old protocol).
- Red-team fixes: Tests section now lists all 17 tests;
  interview Q4 updated (fixed batches, warmup+cosine, clip 1.0,
  seeded batches); resume bullets rewritten with Phase 2 numbers
  (Phase 1 kept as a labeled historical section); demo script
  baseline wording fixed.
- All 17 tests pass. 12 commits on branch phase2 (local only).
- Compute used: training 100.1 min logged (plus ~16 min for the
  interrupted seed-42 partial run), evaluation ~109 min — total
  ~3.75 hours, inside the 4-hour budget.
- Known gap: the web artifact itself (slug tinymind-lab) was NOT
  updated — the repo-side page web/index.html is the canonical
  replacement and needs an artifact edit by the parent. The .git
  directory is 458 MB because snapshot checkpoints were committed
  before being untracked; they are untracked now but remain in
  history (local repo only, no remote).