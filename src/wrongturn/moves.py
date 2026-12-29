"""What could the agent have done instead?

A command is at most two words, a verb and a service, so every possible move can be listed
and the model's exact probability for each one can be computed. No guessing from samples.
"""

from __future__ import annotations

import torch

from .agents import known_services, possible_moves
from .model import GPT
from .tokenizer import OBS, PAD, Tokenizer
from .transcript import prompt


@torch.no_grad()
def move_scores(model: GPT, tok: Tokenizer, alert: str, steps, moves: list[str]) -> torch.Tensor:
    """Log probability of each move, computed exactly from the model."""
    head = prompt(tok, alert, steps)
    tails = [[*tok.encode(m), OBS] for m in moves]
    longest = max(map(len, tails))
    ids = torch.full((len(moves), len(head) + longest), PAD)
    for i, t in enumerate(tails):
        ids[i, : len(head) + len(t)] = torch.tensor(head + t)
    logp = torch.log_softmax(model(ids[:, :-1])[:, len(head) - 1 :], -1)
    out = torch.zeros(len(moves))
    for i, t in enumerate(tails):
        out[i] = sum(logp[i, j, tid] for j, tid in enumerate(t))
    return out


__all__ = ["known_services", "move_scores", "possible_moves"]
