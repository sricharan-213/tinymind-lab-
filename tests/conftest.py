import torch

from tinymind_lab.config import ModelConfig
from tinymind_lab.model import TinyMind


def tiny_model():
    config = ModelConfig(dim=16, n_layer=1, n_head=2, block_size=8,
                         batch_size=4, steps=10, lr=0.001, dropout=0.1,
                         vocab_size=10)
    torch.manual_seed(0)
    return TinyMind(config), config
