import math

import torch
import torch.nn.functional as F

from tinymind_lab.config import ModelConfig
from tinymind_lab.model import TinyMind, count_parameters
from tinymind_lab.tokenizer import CharTokenizer


def save_checkpoint(model, config, tokenizer, step, val_loss, path):
    """Only tensors and plain Python types, so weights_only=True can load it."""
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": config.as_dict(),
            "chars": list(tokenizer.chars),
            "step": int(step),
            "val_loss": float(val_loss),
            "params": int(count_parameters(model)),
        },
        path,
    )


def load_checkpoint(path, device="cpu"):
    # weights_only=True: a checkpoint is data, not executable code.
    ckpt = torch.load(path, map_location=device, weights_only=True)
    config = ModelConfig.from_dict(ckpt["config"])
    tokenizer = CharTokenizer(ckpt["chars"])
    model = TinyMind(config)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, tokenizer, config, ckpt


def visible_context(prompt, config):
    """The part of the prompt the model actually sees (last block_size chars)."""
    return prompt[-config.block_size:]


def next_token_probs(model, tokenizer, prompt, temperature=0.8):
    """Probabilities for the next character after `prompt`.

    Returns (probs list of (char, prob), visible prompt, was_truncated).
    The prompt and the weights are fixed; only temperature changes the
    probabilities, because it divides the logits before softmax.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    config = model.config
    visible = visible_context(prompt, config)
    was_truncated = len(prompt) > config.block_size
    ids = torch.tensor([tokenizer.encode(visible)], dtype=torch.long)
    with torch.no_grad():
        model.eval()
        logits, _ = model(ids)
    last = logits[0, -1, :] / temperature
    probs = F.softmax(last, dim=-1)
    ranked = sorted(
        ((tokenizer.decode([i]), float(p)) for i, p in enumerate(probs)),
        key=lambda t: t[1],
        reverse=True,
    )
    return ranked, visible, was_truncated


def apply_top_k_top_p(logits, top_k=None, top_p=None):
    """Filter logits the same way in Python and in the JS page.

    top_k keeps the k highest logits; top_p (nucleus) keeps the smallest
    set whose cumulative probability is >= top_p. Filtered logits are
    set to -inf, then softmax is applied by the caller. Deterministic:
    no randomness here, only filtering.
    """
    out = logits.clone()
    if top_k is not None and 0 < top_k < out.shape[-1]:
        threshold = torch.topk(out, top_k, dim=-1).values[..., -1:]
        out = torch.where(out < threshold, torch.tensor(float("-inf")), out)
    if top_p is not None and 0.0 < top_p < 1.0:
        probs = F.softmax(out, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        # keep tokens until the cumulative mass first reaches top_p
        keep = cumulative - sorted_probs < top_p
        keep[..., 0] = True  # always keep at least the top token
        mask = torch.zeros_like(out, dtype=torch.bool)
        mask.scatter_(-1, sorted_idx, ~keep)
        out = torch.where(mask, torch.tensor(float("-inf")), out)
    return out


def sample_next_char(model, tokenizer, prompt, temperature=0.8, generator=None,
                     top_k=None, top_p=None):
    """Sample one character, with optional top-k / top-p filtering."""
    config = model.config
    visible = visible_context(prompt, config)
    ids = torch.tensor([tokenizer.encode(visible)], dtype=torch.long)
    with torch.no_grad():
        model.eval()
        logits, _ = model(ids)
    logits = apply_top_k_top_p(logits[0, -1, :] / temperature, top_k, top_p)
    probs = F.softmax(logits, dim=-1)
    if generator is not None:
        idx = torch.multinomial(probs, 1, generator=generator).item()
    else:
        idx = torch.multinomial(probs, 1).item()
    return tokenizer.decode([idx])


def generate_text(model, tokenizer, prompt, max_new_tokens=200,
                  temperature=0.8, seed=None, top_k=None, top_p=None):
    """Generate text. A fixed seed makes the output reproducible."""
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    with torch.no_grad():
        model.eval()
        for _ in range(max_new_tokens):
            small = ids[:, -model.config.block_size:]
            logits, _ = model(small)
            lg = apply_top_k_top_p(
                logits[:, -1, :] / temperature, top_k, top_p)
            probs = F.softmax(lg, dim=-1)
            if generator is not None:
                nxt = torch.multinomial(probs, 1, generator=generator)
            else:
                nxt = torch.multinomial(probs, 1)
            ids = torch.cat([ids, nxt], dim=1)
    return tokenizer.decode(ids[0].tolist())
