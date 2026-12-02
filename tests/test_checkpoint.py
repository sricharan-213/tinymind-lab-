import torch

from tests.conftest import tiny_model
from tinymind_lab.inference import load_checkpoint, next_token_probs, save_checkpoint
from tinymind_lab.tokenizer import CharTokenizer


def test_checkpoint_reload_preserves_logits(tmp_path):
    model, config = tiny_model()
    model.eval()
    chars = [chr(ord("a") + i) for i in range(10)]
    tokenizer = CharTokenizer(chars)
    prompt = "abcde"
    before, _, _ = next_token_probs(model, tokenizer, prompt, temperature=1.0)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(model, config, tokenizer, step=0, val_loss=3.5, path=path)
    model2, tokenizer2, config2, ckpt = load_checkpoint(path)
    after, _, _ = next_token_probs(model2, tokenizer2, prompt, temperature=1.0)
    assert ckpt["step"] == 0
    assert ckpt["val_loss"] == 3.5
    assert ckpt["params"] == sum(p.numel() for p in model.parameters())
    for (c1, p1), (c2, p2) in zip(before, after):
        assert c1 == c2
        assert abs(p1 - p2) < 1e-6
