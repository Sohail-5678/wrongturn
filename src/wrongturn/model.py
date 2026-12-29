"""A small GPT, written from scratch in PyTorch.

Same family as the large ones: rotary positions, RMS norm, multi-head attention, and a
feed-forward layer, stacked four times. About one million weights.

Two ways to run it:
  forward()  whole sequences at once, for training
  step()     one new token per sequence, with a cache, for running the agent

The cache is what makes rewinding cheap. Going back to step 4 means setting the length back
to where step 4 started. Nothing is recomputed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

PARTS = ("q", "k", "v", "o", "up", "down")  # the six matrices in every block


@dataclass
class Config:
    vocab: int = 314
    context: int = 192
    layers: int = 4
    heads: int = 4
    width: int = 128


def norm(x: torch.Tensor) -> torch.Tensor:
    return x * (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()


def rotary(context: int, head_width: int) -> tuple[torch.Tensor, torch.Tensor]:
    speed = 10000.0 ** (-torch.arange(0, head_width, 2).float() / head_width)
    angle = torch.arange(context).float()[:, None] * speed[None]
    return angle.cos(), angle.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Linear(nn.Linear):
    """A plain linear layer that can carry a LoRA adapter: a small, separate, trainable correction."""

    def __init__(self, a: int, b: int):
        super().__init__(a, b, bias=False)
        self.lora_a = self.lora_b = None

    def add_lora(self, rank: int) -> None:
        self.weight.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.randn(rank, self.in_features) / self.in_features**0.5)
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, rank))

    def merge_lora(self) -> None:
        if self.lora_a is not None:
            self.weight.data += self.lora_b.data @ self.lora_a.data
            self.lora_a = self.lora_b = None

    def forward(self, x):
        y = F.linear(x, self.weight)
        return y if self.lora_a is None else y + F.linear(F.linear(x, self.lora_a), self.lora_b)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.heads = c.heads
        self.q, self.k, self.v, self.o = (Linear(c.width, c.width) for _ in range(4))
        self.up, self.down = Linear(c.width, 4 * c.width), Linear(4 * c.width, c.width)

    def split(self, x):
        return x.view(*x.shape[:-1], self.heads, -1).transpose(-2, -3)

    def forward(self, x, cos, sin):
        h = norm(x)
        q, k, v = self.split(self.q(h)), self.split(self.k(h)), self.split(self.v(h))
        y = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v, is_causal=True)
        x = x + self.o(y.transpose(1, 2).flatten(-2))
        return x + self.down(F.relu(self.up(norm(x))).square())


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.head = Linear(c.width, c.vocab)
        cos, sin = rotary(c.context, c.width // c.heads)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for name, p in self.named_parameters():
            zero = name.endswith(("o.weight", "down.weight"))
            nn.init.zeros_(p) if zero else nn.init.normal_(p, std=c.width**-0.5)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        n = idx.shape[1]
        x = self.embed(idx)
        for b in self.blocks:
            x = b(x, self.cos[:n], self.sin[:n])
        return self.head(norm(x))

    def cache(self, batch: int):
        c = self.c
        shape = (c.layers, 2, batch, c.heads, c.context, c.width // c.heads)
        return torch.zeros(shape)

    @torch.no_grad()
    def step(self, tokens: torch.Tensor, pos: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
        """Feed one token to every sequence. Sequences may be at different positions."""
        rows, n = torch.arange(len(tokens)), int(pos.max()) + 1
        cos, sin = self.cos[pos][:, None], self.sin[pos][:, None]
        seen = torch.arange(n)[None] <= pos[:, None]
        mask = torch.zeros(len(tokens), 1, 1, n).masked_fill(~seen[:, None, None], float("-inf"))
        x = self.embed(tokens)
        for i, b in enumerate(self.blocks):
            h = norm(x)
            q, k, v = (f(h).view(len(tokens), b.heads, -1) for f in (b.q, b.k, b.v))
            cache[i, 0, rows, :, pos] = rotate(k, cos, sin)
            cache[i, 1, rows, :, pos] = v
            y = F.scaled_dot_product_attention(
                rotate(q, cos, sin)[:, :, None], cache[i, 0, :, :, :n], cache[i, 1, :, :, :n], attn_mask=mask
            )
            x = x + b.o(y.flatten(1))
            x = x + b.down(F.relu(b.up(norm(x))).square())
        return self.head(norm(x))

    def size(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path) -> None:
        torch.save({"config": asdict(self.c), "weights": self.state_dict()}, path)

    @classmethod
    def load(cls, path) -> GPT:
        d = torch.load(path, weights_only=True)
        m = cls(Config(**d["config"]))
        m.load_state_dict(d["weights"])
        return m.eval()
