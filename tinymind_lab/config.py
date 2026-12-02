from dataclasses import dataclass


@dataclass
class ModelConfig:
    dim: int = 128
    n_layer: int = 4
    n_head: int = 4
    block_size: int = 64
    batch_size: int = 32
    steps: int = 500
    lr: float = 0.001
    dropout: float = 0.1
    vocab_size: int = 65
    seed: int = 42
    warmup_steps: int = 50
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 50
    eval_batches: int = 8

    def as_dict(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d):
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


CONFIGS = {
    "small": ModelConfig(dim=128, n_layer=4, n_head=4, block_size=64,
                         batch_size=32, steps=500, lr=0.001, dropout=0.1),
    "full": ModelConfig(dim=384, n_layer=8, n_head=6, block_size=128,
                        batch_size=64, steps=3000, lr=0.0003, dropout=0.1),
    # Smoke test: same architecture as small, far fewer steps, for a
    # quick end-to-end check on a slow CPU. Labelled as a smoke test
    # wherever its results are shown.
    "smoke": ModelConfig(dim=128, n_layer=4, n_head=4, block_size=64,
                         batch_size=32, steps=50, lr=0.001, dropout=0.1),
}
