# DECISIONS.md — TinyMind Lab Phase 2

- Web artifact files (index.html / assets/model.bin, slug tinymind-lab) are
  NOT on disk in this repo, so they could not be backed up to
  backups/phase1/. Reason: the artifact lives in the artifact system, not
  the repo. The repo-side browser page (web/index.html) is the canonical
  replacement; the artifact itself needs an artifact edit by the parent.
- Subscription caps are not tight (14% of free weekly limit), so the 4-hour
  compute budget is unchanged. Reason: `subscription-status status`, 29 Nov 2026.
- Full model NOT trained here. Reason: 30 s benchmark, batch 64 ctx 128:
  0.068 it/s, so 3,000 steps would take ~12 hours. Colab script written instead.
- Evaluator batching bug found and fixed 29 Nov 2026: evaluate_model
  stepped by 64 but sliced only 32 positions per batch, so it scored
  half the positions and divided by all of them — CE read half the true
  value (1.09 instead of 2.16). Fixed to slice 64, plus a regression
  test comparing against a per-position computation. Reason: an
  independent check (first 200 positions, CE 2.139) disagreed with it.
- N-gram evaluation was too slow (sorted 65 probs per position) and was
  vectorised with numpy; the old slow full-val eval was killed before it
  finished and no numbers from it were kept.
- Context 256 skipped. Reason: 30 s benchmark 0.477 it/s; a 600-step
  screening run would take ~21 min raw plus eval overhead, risking the
  35-minute run cap. Context 128 (1.560 it/s) is kept in the grid.
- VM/service restart on 30 Nov 2026 interrupted the final seed-42 run
  at step 1950 of 2000 (checkpoint val 1.5207). /tmp was cleared, so
  the training log and the run's history.json/run.json (written only
  at the end) were lost. Recovery: the partial run was moved to
  backups/final-s42-interrupted/ (kept, not deleted), seed 42 is
  re-run from scratch, and train.py now writes history.json after
  every eval and restores history + best checkpoint on --resume.
  Reason: a run must survive a restart with its history intact.
9. Snapshot checkpoints (runs/*/snapshots/*.pt) were committed to git
   before .gitignore covered them (62 files, ~26 MB per final run);
   removed from tracking with git rm --cached, kept on disk, and
   added runs/*/snapshots/ to .gitignore. The .git directory stays
   ~458 MB because the blobs remain in history; local-only repo, no
   remote, so this is noted rather than rewritten. Reason: .gitignore
   only excluded checkpoint.pt, not snapshots.
10. README/RESULTS tables now include a Phase 1 reference row from
    results/baseline_before.json, labeled "old protocol: 90/10 split,
    random batches" so Phase 1 numbers are not compared directly
    with Phase 2 shared-protocol numbers. Reason: red-team found the
    Phase 1 reference missing from the table.
