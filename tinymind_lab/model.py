import torch
import torch.nn as nn
import torch.nn.functional as F

from tinymind_lab.config import ModelConfig


class Attention(nn.Module):
    """Causal multi-head self-attention, as written in TinyMind v2.

    Q is what a position looks for, K is what a position offers, V is
    the meaning it shares. scores = Q @ K.T / sqrt(head_dim), then the
    causal mask hides future positions, softmax turns scores into
    weights, and the output is weights @ V.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        dim = config.dim
        self.n_head = config.n_head
        self.head_dim = dim // config.n_head
        self.Wq = nn.Linear(dim, dim, bias=False)
        self.Wk = nn.Linear(dim, dim, bias=False)
        self.Wv = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(config.dropout)
        self.register_buffer(
            "mask", torch.tril(torch.ones(config.block_size, config.block_size))
        )

    def forward(self, x, return_weights=False):
        B, T, C = x.shape
        Q = self.Wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        K = self.Wk(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        V = self.Wv(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        scores = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.drop(weights)
        out = weights @ V
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)
        if return_weights:
            return out, weights
        return out


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        dim = config.dim
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(config)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x


class TinyMind(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        dim = config.dim
        self.token_embed = nn.Embedding(config.vocab_size, dim)
        self.pos_embed = nn.Embedding(config.block_size, dim)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, config.vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embed(idx) + self.pos_embed(
            torch.arange(T, device=idx.device)
        )
        x = self.blocks(x)
        x = self.norm(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]), targets.view(-1)
            )
        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=0.8, generator=None):
        self.eval()
        for _ in range(max_new_tokens):
            small_idx = idx[:, -self.config.block_size:]
            logits, _ = self(small_idx)
            next_logits = logits[:, -1, :] / temperature
            probs = F.softmax(next_logits, dim=-1)
            if generator is not None:
                next_idx = torch.multinomial(probs, 1, generator=generator)
            else:
                next_idx = torch.multinomial(probs, 1)
            idx = torch.cat([idx, next_idx], dim=1)
        return idx

    def attention_weights(self, idx, layer=0):
        """Attention weights for one layer: shape (B, n_head, T, T).

        Runs the model up to that layer and returns the weights from
        that layer's Attention module, without changing the maths.
        """
        with torch.no_grad():
            self.eval()
            x = self.token_embed(idx) + self.pos_embed(
                torch.arange(idx.shape[1], device=idx.device)
            )
            for i, block in enumerate(self.blocks):
                if i == layer:
                    _, weights = block.attn(block.norm1(x), return_weights=True)
                    return weights
                x = block(x)
            raise ValueError(f"layer {layer} out of range")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
