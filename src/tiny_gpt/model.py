"""The transformer. Same parts as a modern large model, at a small size.

Shapes in comments: B stories, T tokens, H heads, D numbers per head.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    context: int
    dim: int
    layers: int
    heads: int


def rotary_table(head_dim: int, context: int) -> tuple[Tensor, Tensor]:
    """Cosine and sine of one angle per position and per pair of numbers."""
    speed = 10_000 ** (-torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(context).float(), speed)
    return angles.cos(), angles.sin()


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Turn each pair of numbers by an angle that depends on the token's position.

    The match between two tokens then depends on how far apart they are.
    """
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class Cache:
    """Keys and values of earlier tokens, so generation only computes the newest one."""

    def __init__(self):
        self.layers: dict[int, tuple[Tensor, Tensor]] = {}

    @property
    def length(self) -> int:
        return self.layers[0][0].size(2) if self.layers else 0

    def extend(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        if layer in self.layers:
            old_k, old_v = self.layers[layer]
            k, v = torch.cat((old_k, k), dim=2), torch.cat((old_v, v), dim=2)
        self.layers[layer] = (k, v)
        return k, v


class Attention(nn.Module):
    """Each token looks back at earlier tokens and gathers what is relevant."""

    def __init__(self, cfg: ModelConfig, layer: int):
        super().__init__()
        self.heads, self.layer = cfg.heads, layer
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: Cache | None) -> Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)  # B H T D
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if cache is not None:
            k, v = cache.extend(self.layer, k, v)
        # A lone new token may see everything before it. Several tokens need the causal mask.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class FeedForward(nn.Module):
    """Each token thinks about what it gathered. One branch gates the other (SwiGLU)."""

    def __init__(self, dim: int):
        super().__init__()
        hidden = 64 * math.ceil(dim * 8 / 3 / 64)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer: int):
        super().__init__()
        self.attention_norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        self.attention = Attention(cfg, layer)
        self.feed_forward_norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        self.feed_forward = FeedForward(cfg.dim)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: Cache | None) -> Tensor:
        x = x + self.attention(self.attention_norm(x), cos, sin, cache)
        return x + self.feed_forward(self.feed_forward_norm(x))


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        cos, sin = rotary_table(cfg.dim // cfg.heads, cfg.context)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        for name, weight in self.named_parameters():
            if weight.dim() == 2:
                # Layers that add to the running total start smaller, so depth stays stable.
                adds = name.endswith(("out.weight", "down.weight"))
                nn.init.normal_(weight, std=0.02 / (math.sqrt(2 * cfg.layers) if adds else 1))

    def forward(self, ids: Tensor, cache: Cache | None = None) -> Tensor:
        """Scores for the next token at every position: B T vocab."""
        start = cache.length if cache else 0
        end = start + ids.size(1)
        if end > self.cfg.context:
            raise ValueError(f"{end} tokens do not fit in a context of {self.cfg.context}")
        if start and ids.size(1) > 1:
            raise ValueError("after the prompt, add one token at a time")
        cos, sin = self.cos[start:end], self.sin[start:end]
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x, cos, sin, cache)
        # The embedding table is reused as the output layer, which saves weights.
        return F.linear(self.norm(x), self.embed.weight)

    def loss(self, ids: Tensor, targets: Tensor) -> Tensor:
        return F.cross_entropy(self(ids).flatten(0, 1).float(), targets.flatten())

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
