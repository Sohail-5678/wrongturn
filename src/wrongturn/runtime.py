"""Run the trained model with nothing but NumPy.

PyTorch is needed to train the model, not to use it. This reads the same one-byte-per-weight
file as the browser and gives the same answers, so the command line tools stay small.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .tokenizer import END, OBS, Tokenizer

DATA = Path(__file__).parent / "data"
PARTS = 6  # q, k, v, o, up, down


@dataclass
class Memory:
    """What the model has worked out for the tokens it has read, one slot per token.

    To rewind a run, make `length` smaller. Later slots are simply written over.
    """

    keys: list[np.ndarray]
    values: list[np.ndarray]
    length: int = 0


def norm(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


@dataclass
class TinyModel:
    config: dict
    tok: Tokenizer
    matrices: list[np.ndarray] = field(repr=False)

    @classmethod
    def load(cls, folder: Path = DATA) -> TinyModel:
        about, blob = json.loads((folder / "model.json").read_text()), (folder / "model.bin").read_bytes()
        c = about["config"]
        d, pad = c["width"], -(-c["vocab"] // 4) * 4
        block = [(d, d)] * 4 + [(d, 4 * d), (4 * d, d)]
        shapes = [(c["vocab"], d), *block * c["layers"], (d, pad)]
        rows = sum(r for r, _ in shapes)
        scale = np.frombuffer(blob, np.float32, rows)
        small = np.frombuffer(blob, np.int8, offset=rows * 4)
        out, r0, at = [], 0, 0
        for r, k in shapes:
            out.append(small[at : at + r * k].reshape(r, k) * scale[r0 : r0 + r, None])
            r0, at = r0 + r, at + r * k
        return cls(c, Tokenizer.from_json(about["vocabulary"]), out)

    def __post_init__(self) -> None:
        c, hw = self.config, self.config["width"] // self.config["heads"]
        angle = np.arange(c["context"])[:, None] * 10000.0 ** (-np.arange(0, hw, 2) / hw)
        self.cos, self.sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)

    def memory(self) -> Memory:
        c = self.config
        empty = lambda: np.zeros((c["heads"], c["context"], c["width"] // c["heads"]), np.float32)  # noqa: E731
        return Memory([empty() for _ in range(c["layers"])], [empty() for _ in range(c["layers"])])

    def feed(self, memory: Memory, ids: list[int]) -> np.ndarray:
        """Read more tokens. Returns the scores for the token that comes next."""
        c, n, m = self.config, memory.length, len(ids)
        heads, end = c["heads"], n + m
        x = self.matrices[0][ids]
        cos, sin = self.cos[n:end], self.sin[n:end]
        ahead = np.triu(np.full((m, end), -np.inf, np.float32), n + 1)  # no looking at later tokens
        split = lambda y: y.reshape(m, heads, -1).transpose(1, 0, 2)  # noqa: E731

        def rotate(y: np.ndarray) -> np.ndarray:
            a, b = np.split(y, 2, -1)
            return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)

        for i in range(c["layers"]):
            q, k, v, o, up, down = self.matrices[1 + i * PARTS : 1 + (i + 1) * PARTS]
            h = norm(x)
            memory.keys[i][:, n:end], memory.values[i][:, n:end] = rotate(split(h @ k)), split(h @ v)
            match = rotate(split(h @ q)) @ memory.keys[i][:, :end].transpose(0, 2, 1) / (c["width"] // heads) ** 0.5
            y = softmax(match + ahead) @ memory.values[i][:, :end]
            x = x + y.transpose(1, 0, 2).reshape(m, -1) @ o
            x = x + np.maximum(norm(x) @ up, 0) ** 2 @ down
        memory.length = end
        return (norm(x[-1]) @ self.matrices[-1])[: c["vocab"]]

    def write(self, memory: Memory, scores: np.ndarray, rng: np.random.Generator, temperature: float = 1.0) -> str:
        """Write one command, token by token."""
        words: list[int] = []
        while len(words) < 6:
            t = (
                int(scores.argmax())
                if temperature <= 0
                else int(rng.choice(len(scores), p=softmax(scores.astype(np.float64) / temperature)))
            )
            if t in (OBS, END):
                break
            words.append(t)
            scores = self.feed(memory, [t])
        return self.tok.decode(words)

    def chances(self, memory: Memory, scores: np.ndarray, moves: list[str]) -> list[float]:
        """The exact probability of each move coming next, after what is in memory."""
        here, out = memory.length, []
        known: dict[tuple, np.ndarray] = {(): np.log(softmax(scores))}
        for move in moves:
            ids, total = [*self.tok.encode(move), OBS], 0.0
            for i, t in enumerate(ids):
                head = tuple(ids[:i])
                if head not in known:  # moves that begin with the same word share this work
                    memory.length = here
                    known[head] = np.log(softmax(self.feed(memory, list(head))))
                total += float(known[head][t])
            out.append(float(np.exp(total)))
        memory.length = here
        return out
