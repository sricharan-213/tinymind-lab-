"""N-gram baselines: next character from only the previous n-1 characters.

Add-one smoothing, counts fit on the training portion only.
P(next | context) = (count(context, next) + 1) / (count(context) + vocab).
"""
import math
from collections import Counter, defaultdict


class NGramBaseline:
    """n=1 is unigram (no context), n=2 bigram, n=3 trigram."""

    def __init__(self, n, vocab_size):
        assert n >= 1
        self.n = n
        self.vocab_size = vocab_size
        self.counts = defaultdict(Counter)
        self.totals = Counter()

    def fit(self, train_ids):
        """Count (context -> next token) with numpy bincount (fast on
        ~1M tokens); the stored structures keep the Counter layout so
        prob() is unchanged."""
        import numpy as np

        ids = np.asarray([int(i) for i in train_ids], dtype=np.int64)
        if self.n == 1:
            counts = np.bincount(ids, minlength=self.vocab_size)
            for v, c in enumerate(counts):
                if c:
                    self.counts[()][int(v)] = int(c)
                    self.totals[()] += int(c)
            return self
        if self.n == 2:
            ctx = ids[:-1]
            tgt = ids[1:]
        else:
            ctx = ids[:-2] * self.vocab_size + ids[1:-1]
            tgt = ids[2:]
        flat = np.bincount(ctx * self.vocab_size + tgt,
                           minlength=self.vocab_size ** self.n)
        matrix = flat.reshape(-1, self.vocab_size)
        for r in range(matrix.shape[0]):
            row = matrix[r]
            if row.sum() == 0:
                continue
            key = (int(r),) if self.n == 2 else (int(r // self.vocab_size),
                                                  int(r % self.vocab_size))
            for v, c in enumerate(row):
                if c:
                    self.counts[key][int(v)] = int(c)
            self.totals[key] = int(row.sum())
        return self

    def prob(self, context_ids, nxt):
        ctx = tuple(int(c) for c in context_ids[-(self.n - 1):]) if self.n > 1 else ()
        total = self.totals.get(ctx, 0)
        count = self.counts.get(ctx, {}).get(int(nxt), 0)
        return (count + 1) / (total + self.vocab_size)

    def cross_entropy(self, context_ids_list, target_ids):
        """Mean CE in nats over (context, target) pairs."""
        total = 0.0
        for ctx, target in zip(context_ids_list, target_ids):
            total += -math.log(self.prob(ctx, target))
        return total / len(target_ids) if target_ids else float("nan")


class BigramBaseline(NGramBaseline):
    """Backwards-compatible name for the Phase 1 bigram baseline."""

    def __init__(self, vocab_size):
        super().__init__(n=2, vocab_size=vocab_size)
