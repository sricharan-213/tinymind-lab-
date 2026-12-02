"""Phase 2 tests: splits, batches, tokenizer vocab, n-grams, evaluator,
determinism, freeze guard, temperature, top-k/top-p, attention layers.
"""
import math

import pytest
import torch

from tinymind_lab.baseline import NGramBaseline
from tinymind_lab.config import ModelConfig
from tinymind_lab.data import fixed_eval_batches, get_batch, load_data, split_3way
from tinymind_lab.evaluate import evaluate, evaluate_ngram, shared_targets
from tinymind_lab.inference import apply_top_k_top_p
from tinymind_lab.model import TinyMind
from tests.conftest import tiny_model


def test_split_boundaries_no_window_crosses():
    text = "abcdefghij" * 1000
    train, val, test, info = split_3way(text, 0.8, 0.1)
    assert len(train) == 8000 and len(val) == 1000 and len(test) == 1000
    assert train + val + test == text
    assert info["train_end"] == 8000 and info["val_end"] == 9000


def test_get_batch_target_shift():
    cfg = ModelConfig(dim=16, n_layer=1, n_head=2, block_size=8,
                      batch_size=4, steps=10, lr=0.001, dropout=0.1, vocab_size=10)
    data = torch.arange(100)
    g = torch.Generator()
    g.manual_seed(7)
    x, y = get_batch(data, cfg, generator=g)
    assert x.shape == (4, 8) and y.shape == (4, 8)
    assert torch.equal(y, x + 1)  # targets are inputs shifted by one


def test_tokenizer_vocab_from_train_only():
    _, train, val, test, info = load_data()
    assert info["vocab_size"] == 65
    assert info["missing_chars"] == []
    assert info["train_chars"] == 892315
    assert info["val_chars"] == 111539
    assert info["test_chars"] == 111540
    assert info["split_point"] == 892315 and info["val_end"] == 1003854


def test_ngram_hand_computed():
    # Toy text "ababa": bigrams a->b (2), b->a (2). With vocab 2, add-one:
    # P(b|a) = (2+1)/(2+2) = 0.75, P(a|b) = 0.75, P(a|a) = (0+1)/4 = 0.25.
    base = NGramBaseline(2, vocab_size=2).fit([0, 1, 0, 1, 0])
    assert abs(base.prob([0], 1) - 0.75) < 1e-9
    assert abs(base.prob([1], 0) - 0.75) < 1e-9
    assert abs(base.prob([0], 0) - 0.25) < 1e-9
    # Unigram on "ababa": a appears 3/5, b 2/5; add-one with vocab 2:
    # P(a) = (3+1)/(5+2) = 4/7.
    uni = NGramBaseline(1, vocab_size=2).fit([0, 1, 0, 1, 0])
    assert abs(uni.prob([], 0) - 4 / 7) < 1e-9
    # Trigram on "abcabc": context (a,b) appears twice, both followed by c.
    # P(c | a,b) = (2+1)/(2+3) = 0.6 with add-one smoothing, vocab 3.
    tri = NGramBaseline(3, vocab_size=3).fit([0, 1, 2, 0, 1, 2])
    assert abs(tri.prob([0, 1], 2) - 0.6) < 1e-9


def test_shared_targets_include_tail():
    data = torch.arange(200)
    pos = shared_targets(data, min_prefix=64)
    assert pos[0] == 64 and pos[-1] == 199  # tail included
    assert len(pos) == 136


def test_evaluator_on_toy_model():
    model, cfg = tiny_model()
    model.eval()
    data = torch.arange(10).repeat(30) % 10
    from tinymind_lab.evaluate import evaluate_model
    out = evaluate_model(model, data, cfg, positions=list(range(64, 200)))
    assert out["n_targets"] == 136
    assert 0 <= out["top1_acc"] <= 1 and 0 <= out["top5_acc"] <= 1
    assert out["ce_nats"] > 0
    assert len(out["calibration"]) > 0
    # Regression: every position must be scored (a batching bug once
    # scored half the positions but divided by all of them).
    import torch.nn.functional as F
    tot = 0.0
    with torch.no_grad():
        for t in range(64, 200):
            x = data[t - cfg.block_size:t].unsqueeze(0)
            logits, _ = model(x)
            tot += -float(F.log_softmax(logits[0, -1, :], dim=-1)[int(data[t])])
    assert abs(out["ce_nats"] - tot / 136) < 1e-5


def test_determinism_tiny_run():
    """Two tiny training runs with the same seed give identical histories."""
    import copy
    from tinymind_lab.train import estimate_loss_fixed  # noqa: F401  (import check)
    from tinymind_lab.data import fixed_eval_batches as feb
    cfg = ModelConfig(dim=16, n_layer=1, n_head=2, block_size=8,
                      batch_size=4, steps=10, lr=0.001, dropout=0.1, vocab_size=10)
    data = torch.arange(200) % 10

    def run_once():
        torch.manual_seed(42)
        gen = torch.Generator()
        gen.manual_seed(42)
        m = TinyMind(cfg)
        opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr)
        losses = []
        for _ in range(5):
            x, y = get_batch(data, cfg, generator=gen)
            _, loss = m(x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        return losses

    assert run_once() == run_once()


def test_freeze_guard():
    with pytest.raises(RuntimeError, match="frozen"):
        evaluate("runs/small/checkpoint.pt", split="test", frozen=False)


def test_temperature_handling():
    from tinymind_lab.inference import next_token_probs
    model, cfg = tiny_model()
    model.eval()
    from tinymind_lab.tokenizer import CharTokenizer
    tok = CharTokenizer([chr(ord("a") + i) for i in range(10)])
    ranked, _, _ = next_token_probs(model, tok, "abcde", temperature=1.0)
    assert abs(sum(p for _, p in ranked) - 1.0) < 1e-6
    with pytest.raises(ValueError):
        next_token_probs(model, tok, "abcde", temperature=0.0)


def test_top_k_top_p_filtering():
    logits = torch.tensor([3.0, 2.0, 1.0, 0.0])
    probs = torch.softmax(apply_top_k_top_p(logits, top_k=2), -1)
    assert probs[2] == 0 and probs[3] == 0
    assert abs(float(probs.sum()) - 1.0) < 1e-6
    probs = torch.softmax(apply_top_k_top_p(logits, top_p=0.9), -1)
    assert probs[3] == 0  # 4th token is outside the 0.9 nucleus
    assert abs(float(probs.sum()) - 1.0) < 1e-6
    # top_k=1 keeps only the top token
    probs = torch.softmax(apply_top_k_top_p(logits, top_k=1), -1)
    assert probs[0] == 1.0


def test_attention_weights_layer_selection():
    model, cfg = tiny_model()
    model.eval()
    x = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    w0 = model.attention_weights(x, layer=0)
    assert w0.shape == (1, 2, 8, 8)
    # rows sum to 1 (softmax over keys)
    assert torch.allclose(w0.sum(dim=-1), torch.ones(1, 2, 8), atol=1e-5)
    with pytest.raises(ValueError):
        model.attention_weights(x, layer=99)


def test_fixed_eval_batches_deterministic():
    cfg = ModelConfig(dim=16, n_layer=1, n_head=2, block_size=8,
                      batch_size=4, steps=10, lr=0.001, dropout=0.1, vocab_size=10)
    data = torch.arange(200)
    a = fixed_eval_batches(data, cfg, 3, seed=5)
    b = fixed_eval_batches(data, cfg, 3, seed=5)
    for (x1, y1), (x2, y2) in zip(a, b):
        assert torch.equal(x1, x2) and torch.equal(y1, y2)
