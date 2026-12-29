"""A byte pair encoding tokenizer, written from scratch.

Training: start with single characters, then keep joining the pair that appears most often.
Common words such as " checkout" end up as one token. Digits are never joined, so the model
sees every digit of a clock or a percentage.
"""

from __future__ import annotations

import json
import re
from collections import Counter

SPECIAL = ["<pad>", "<alert>", "<act>", "<obs>", "<end>"]
PAD, ALERT, ACT, OBS, END = range(5)
WORDS = re.compile(r" ?[a-z]+| ?[0-9]|[^a-z0-9]")


class Tokenizer:
    def __init__(self, merges: list[tuple[str, str]], alphabet: list[str]):
        self.merges, self.alphabet = merges, alphabet
        self.vocab = SPECIAL + alphabet + [a + b for a, b in merges]
        self.ids = {t: i for i, t in enumerate(self.vocab)}
        self.rank = {pair: i for i, pair in enumerate(merges)}
        self.cache: dict[str, list[int]] = {}

    @classmethod
    def train(cls, texts: list[str], size: int) -> Tokenizer:
        words = Counter(w for t in texts for w in WORDS.findall(" " + t))
        split = {w: list(w) for w in words}
        alphabet = sorted({c for w in words for c in w})
        merges: list[tuple[str, str]] = []
        while len(SPECIAL) + len(alphabet) + len(merges) < size:
            pairs: Counter = Counter()
            for w, parts in split.items():
                if not parts[-1].isdigit():
                    for pair in zip(parts, parts[1:], strict=False):
                        pairs[pair] += words[w]
            if not pairs:
                break
            best = max(pairs, key=lambda p: (pairs[p], p))
            merges.append(best)
            for w, parts in split.items():
                split[w] = _join(parts, best)
        return cls(merges, alphabet)

    def _word(self, w: str) -> list[int]:
        if w not in self.cache:
            parts = list(w)
            while not parts[-1].isdigit() and len(parts) > 1:
                pair = min(zip(parts, parts[1:], strict=False), key=lambda p: self.rank.get(p, 1 << 30))
                if pair not in self.rank:
                    break
                parts = _join(parts, pair)
            self.cache[w] = [self.ids[p] for p in parts if p in self.ids]
        return self.cache[w]

    def encode(self, text: str) -> list[int]:
        """Every piece of text starts with a space, so a word is the same token wherever it appears."""
        return [i for w in WORDS.findall(" " + text) for i in self._word(w)]

    def decode(self, ids) -> str:
        return "".join(self.vocab[i] for i in ids if i >= len(SPECIAL)).strip()

    def __len__(self) -> int:
        return len(self.vocab)

    def to_json(self) -> dict:
        return {"alphabet": self.alphabet, "merges": [list(m) for m in self.merges]}

    @classmethod
    def from_json(cls, d: dict) -> Tokenizer:
        return cls([tuple(m) for m in d["merges"]], d["alphabet"])

    @classmethod
    def load(cls, path) -> Tokenizer:
        with open(path) as f:
            return cls.from_json(json.load(f))


def _join(parts: list[str], pair: tuple[str, str]) -> list[str]:
    out, i = [], 0
    while i < len(parts):
        if i + 1 < len(parts) and (parts[i], parts[i + 1]) == pair:
            out.append(parts[i] + parts[i + 1])
            i += 2
        else:
            out.append(parts[i])
            i += 1
    return out
