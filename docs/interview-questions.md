# Interview questions — TinyMind Lab

Study these with the code open. Each answer names the function to look at.

## 1. How does a character become a number, and then a vector?

The tokenizer is character-level: every unique character in Tiny
Shakespeare gets one id in a fixed dictionary. `CharTokenizer.encode`
in `tinymind_lab/tokenizer.py` turns text into ids, and `decode` turns
ids back into text. In `TinyMind.forward` (`tinymind_lab/model.py`)
the id is just an address: `token_embed` looks up a learned vector
for that id, and `pos_embed` adds a vector for the position, so the
same letter in two places gets a different final vector.

## 2. Walk me through attention — Q, K, V, masking, softmax.

In `Attention.forward` (`tinymind_lab/model.py`): the input is
projected three ways with `Wq`, `Wk`, `Wv` (all `nn.Linear(dim, dim,
bias=False)`), then split into heads. Scores are `Q @ K.T /
sqrt(head_dim)`. The causal mask, built once with `torch.tril`, is
applied with `masked_fill(mask == 0, -inf)` so a position can never
look at a future character. `softmax` turns the scores into weights
that add up to 1, dropout is applied to the weights during training,
and the output is `weights @ V`, the heads are joined back together,
and `proj` mixes them.

## 3. How do you know the mask actually works?

`tests/test_causal.py` — `test_causal_masking`. Build a tiny model,
put it in eval mode (so dropout is off), run two inputs that differ
only in the last character, and check the logits at all earlier
positions are unchanged. If the mask leaked, a later character would
change an earlier prediction.

## 4. How does training work, and how do you pick the best model?

`train` in `tinymind_lab/train.py`: each step, `get_batch`
(`tinymind_lab/data.py`) samples random windows of `block_size`
characters from a seeded `torch.Generator`, with targets shifted by
one, so the model always predicts the next character. Loss is
cross-entropy, the optimiser is AdamW with a warmup + cosine-decay
schedule (`lr_at`), gradients are clipped at 1.0, and the loop is
`zero_grad`, `backward`, `step`. Every 50 steps (short runs) or 250
steps (long runs) `estimate_loss_fixed` measures train and validation
loss on the same fixed set of evaluation batches, chosen once per
run — so two runs with the same seed produce identical loss
histories. The checkpoint is saved only when validation loss
improves, so `checkpoint.pt` is the best model by validation loss,
not just the last one.

## 5. What does the bigram baseline prove, and what does it not prove?

`BigramBaseline` in `tinymind_lab/baseline.py` predicts the next
character from only the previous character, with add-one smoothing,
fitted on the training part only. `evaluate` in
`tinymind_lab/evaluate.py` scores it and the Transformer on the same
validation target positions. The Transformer wins because it sees up
to `block_size` characters of context, not one — so the gap measures
the value of longer context, not magic. It does not prove the model
understands Shakespeare; it only proves it predicts the next
character better on this small dataset.
