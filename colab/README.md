# Train the full TinyMind model in Colab — NOT RUN HERE

On the home VM the full model (dim 384, 8 layers, 6 heads, 14,283,329
parameters, batch 64, context 128) benchmarks at **0.068 it/s**, so
3,000 steps would take about **12 hours**. Do not train it on the VM.
Run it in Colab on a T4 GPU instead.

## Copy-paste commands (Colab, GPU runtime)

```bash
# 1. Get the repo (replace with your own repo URL once it exists)
git clone <your-repo-url>
cd tinymind-lab

# 2. Install (CPU torch is fine in Colab too, but use the GPU build)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 3. Download the data (same Tiny Shakespeare, same sha256)
python -c "from tinymind_lab.data import download_data; download_data()"

# 4. Train the full model (about 3,000 steps)
python colab/train_full.py --steps 3000 --out runs/full --seed 42

# 5. Evaluate it on the shared protocol (val split)
python -m tinymind_lab.evaluate runs/full/checkpoint.pt --split val

# 6. Download the checkpoint back to your machine
#    In Colab: Files panel -> runs/full/checkpoint.pt -> Download.
#    Put it in tinymind-lab/runs/full/ on the VM, then run here:
#    .venv/bin/python -m tinymind_lab.evaluate runs/full/checkpoint.pt --split val
```

## What to report back
- `runs/full/run.json` (steps, train/val loss, time, device)
- `runs/full/eval-*.json` (Transformer + unigram/bigram/trigram, val split)
- The checkpoint file itself, so the demo can load it.

## Do not
- Do not run the test split in Colab. Test is evaluated once, after the
  freeze flag, on the VM (`--split test --frozen`).
- Do not change the model code in Colab; the training code is the same
  `tinymind_lab/train.py` used on the VM.
