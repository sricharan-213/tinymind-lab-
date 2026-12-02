"""Data: download, split, encode, batch. Split first, encode second.

The raw text is split by character index BEFORE any window is built,
so no training window can cross a split boundary. The tokenizer
vocabulary is built from the TRAIN portion only; the Phase 2 train
portion (80%) still contains all 65 characters, so the mapping is
identical to Phase 1 and old checkpoints still load.
"""
import hashlib
import urllib.request
from pathlib import Path

import torch

DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt"
)
DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "input.txt"
# Fixed minimum prefix for the shared evaluation protocol (see
# tinymind_lab/evaluate.py): targets are scored from this index onward
# in each split, so models with different contexts are scored on
# identical target positions.
MIN_PREFIX = 64


def download_data(path=DEFAULT_DATA_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(DATA_URL, path)
    return path


def load_text(path=DEFAULT_DATA_PATH):
    return Path(path).read_text(encoding="utf-8")


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_text(text, train_fraction=0.9):
    """Two-way split (Phase 1 compat): raw text first, then encode."""
    split_point = int(train_fraction * len(text))
    return text[:split_point], text[split_point:], split_point


def split_3way(text, train_fraction=0.8, val_fraction=0.1):
    """80/10/10 split by character index, before any windowing."""
    n = len(text)
    train_end = int(train_fraction * n)
    val_end = train_end + int(val_fraction * n)
    return text[:train_end], text[train_end:val_end], text[val_end:], {
        "train_end": train_end,
        "val_end": val_end,
        "train_fraction": train_fraction,
        "val_fraction": val_fraction,
        "test_fraction": 1.0 - train_fraction - val_fraction,
    }


def load_data(path=DEFAULT_DATA_PATH, train_fraction=0.8, val_fraction=0.1):
    """Return (tokenizer, train, val, test, info).

    Vocab is built from the train portion only. Any character in val/test
    that is missing from train is reported in info["missing_chars"] and
    encoded as the first vocab character (logged, not silently dropped);
    for Tiny Shakespeare this list is empty.
    """
    from tinymind_lab.tokenizer import CharTokenizer

    text = load_text(path)
    train_text, val_text, test_text, split_info = split_3way(
        text, train_fraction, val_fraction
    )
    tokenizer = CharTokenizer.from_text(train_text)
    missing = sorted(
        {ch for ch in val_text + test_text if ch not in tokenizer.encode_map}
    )
    if missing:
        print(f"WARNING: characters in val/test missing from train vocab: {missing!r}")

    def encode_safe(part):
        ids, bad = tokenizer.try_encode(part)
        if ids is None:  # only possible if missing is non-empty
            ids = [tokenizer.encode_map.get(ch, 0) for ch in part]
        return torch.tensor(ids, dtype=torch.long)

    train_data = encode_safe(train_text)
    val_data = encode_safe(val_text)
    test_data = encode_safe(test_text)
    info = {
        "source": DATA_URL,
        "path": str(path),
        "sha256": sha256_text(text),
        "total_chars": len(text),
        "train_chars": len(train_text),
        "val_chars": len(val_text),
        "test_chars": len(test_text),
        "split_point": split_info["train_end"],
        "val_end": split_info["val_end"],
        "train_fraction": train_fraction,
        "val_fraction": val_fraction,
        "test_fraction": split_info["test_fraction"],
        "vocab_size": tokenizer.vocab_size,
        "chars": tokenizer.chars,
        "missing_chars": missing,
    }
    return tokenizer, train_data, val_data, test_data, info


def get_batch(data, config, generator=None):
    """One random batch; targets are inputs shifted by one.

    Pass a seeded torch.Generator for reproducible training; without
    one the batch is random (kept only for quick interactive use).
    """
    ix = torch.randint(
        len(data) - config.block_size, (config.batch_size,), generator=generator
    )
    x = torch.stack([data[i:i + config.block_size] for i in ix])
    y = torch.stack([data[i + 1:i + config.block_size + 1] for i in ix])
    return x, y


def fixed_eval_batches(data, config, n_batches, seed):
    """A fixed list of (x, y) batches, chosen once per run.

    Same seed -> same batches -> deterministic estimate_loss and
    checkpoint selection.
    """
    g = torch.Generator()
    g.manual_seed(seed)
    return [get_batch(data, config, generator=g) for _ in range(n_batches)]
