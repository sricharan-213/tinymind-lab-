import torch

from tests.conftest import tiny_model


def test_causal_masking():
    """Changing a later input character must not change earlier logits.

    In eval mode dropout is off, so the only way a later character
    could affect an earlier position is a broken causal mask.
    """
    model, _ = tiny_model()
    model.eval()
    x1 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    x2 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 9]])
    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)
    # positions 0..6 predict from inputs up to position 6; the change
    # is at input position 7, so logits at positions 0..6 must match
    assert torch.allclose(logits1[:, :7, :], logits2[:, :7, :], atol=1e-6)
    # the last position may change, because it sees the changed input
    assert not torch.allclose(logits1[:, 7, :], logits2[:, 7, :])
