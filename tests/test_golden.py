"""Golden-output test: the Attention maths must never change silently.

Fixed seed (0, via tests.conftest.tiny_model), fixed input, and the
output logits stored in tests/golden_logits.json. If this test fails,
the Attention/Block forward pass changed — do not "fix" the golden
file; find the code change.
"""
import json

import torch

from tests.conftest import tiny_model


def test_golden_attention_output():
    model, _ = tiny_model()
    model.eval()
    x = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    with torch.no_grad():
        logits, _ = model(x)
    with open("tests/golden_logits.json", encoding="utf-8") as f:
        expected = torch.tensor(json.load(f))
    assert logits.shape == expected.shape
    assert torch.allclose(logits, expected, atol=1e-6)
