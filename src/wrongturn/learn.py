"""Learn from wrong turns.

Each lesson is one moment from a failed run: what the agent had read so far, the move it made,
and the move that would have worked. DPO (direct preference optimization) then nudges the
model to prefer the better move, and only on that one decision.

Mistakes alone are a risky teacher. A model that only hears "rolling back was wrong" can become
afraid of rolling back, even where it has to. So every training step also rereads a few won runs.

The original weights stay frozen. What is learned goes into a LoRA adapter: two thin matrices
next to each big one. It is about 4% of the model's size and can be taken off again.

The browser runs the same maths with every gradient spelled out: web/src/engine/learn.ts.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import GPT, Linear
from .tokenizer import ACT, ALERT, OBS, PAD, Tokenizer
from .transcript import prompt

Won = tuple[str, list[tuple[str, str]]]  # the alert and the steps of a run that was won


@dataclass
class Lesson:
    alert: str
    steps: list[tuple[str, str]]  # what had happened before this decision
    better: str
    worse: str


def _score(model: GPT, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Log probability of the marked tokens in each row."""
    logp = torch.log_softmax(model(ids[:, :-1]).float(), -1)
    return (logp.gather(-1, ids[:, 1:, None])[..., 0] * mask[:, 1:]).sum(-1)


def encode(tok: Tokenizer, lessons: list[Lesson]) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows 2i and 2i+1 are the better and the worse move of lesson i."""
    if not lessons:
        raise ValueError("there is nothing to learn from")
    rows = []
    for x in lessons:
        head = prompt(tok, x.alert, x.steps)
        for move in (x.better, x.worse):
            words = [*tok.encode(move), OBS]
            rows.append((head + words, [0] * len(head) + [1] * len(words)))
    return _table(rows)


def encode_runs(tok: Tokenizer, runs: list[Won]) -> tuple[torch.Tensor, torch.Tensor]:
    """One row per run. Only the agent's own words are judged, never the replies of the tools."""
    rows = []
    for alert, steps in runs:
        ids = [ALERT, *tok.encode(alert)]
        mask = [0] * len(ids)
        for command, reply in steps:
            c, r = tok.encode(command), tok.encode(reply)
            ids += [ACT, *c, OBS, *r]
            mask += [0, *[1] * (len(c) + 1), *[0] * len(r)]
        rows.append((ids, mask))
    return _table(rows)


def _table(rows: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
    longest = max(len(ids) for ids, _ in rows)
    ids, mask = torch.full((len(rows), longest), PAD), torch.zeros(len(rows), longest)
    for i, (words, judged) in enumerate(rows):
        ids[i, : len(words)], mask[i, : len(words)] = torch.tensor(words), torch.tensor(judged, dtype=torch.float)
    return ids, mask


def add_lora(model: GPT, rank: int = 4, seed: int = 0) -> list[torch.nn.Parameter]:
    torch.manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(False)
    layers = [m for b in model.blocks for m in b.modules() if isinstance(m, Linear)]
    for m in layers:
        m.add_lora(rank)
    return [p for m in layers for p in (m.lora_a, m.lora_b)]


def learn(model: GPT, tok: Tokenizer, lessons: list[Lesson], won: list[Won] = (), **how) -> list[float]:
    """Learn from single decisions, and from runs that went well. Changes the model in place, returns the losses."""
    return dpo(model, *encode(tok, lessons), keep=encode_runs(tok, won) if won else None, **how)


def dpo(
    model: GPT,
    ids: torch.Tensor,
    mask: torch.Tensor,
    keep: tuple[torch.Tensor, torch.Tensor] | None = None,
    steps: int = 60,
    batch: int = 16,
    reread: int = 8,
    lr: float = 1e-3,
    beta: float = 0.3,
    weight: float = 1.0,
    rank: int = 4,
    seed: int = 0,
) -> list[float]:
    """Train a LoRA adapter with DPO, then fold it into the model. Row 2i should beat row 2i+1.

    `keep` holds runs that were won. A few of them are reread at every step, so that the model stays good
    at everything the lessons do not mention.
    """
    if not len(ids) and not keep:
        raise ValueError("there is nothing to learn from")
    params = add_lora(model, rank, seed)
    gen, losses = torch.Generator().manual_seed(seed), []
    next_lessons, next_runs = _shuffled(len(ids) // 2, gen), _shuffled(len(keep[0]) if keep else 0, gen)
    if len(ids):
        with torch.no_grad():  # the adapter starts at zero, so this is the original model's opinion
            before = torch.cat(
                [_score(model, *_trim(ids[i : i + 64], mask[i : i + 64])) for i in range(0, len(ids), 64)]
            )
        before = before[0::2] - before[1::2]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    for step in range(steps):
        loss = torch.zeros(())
        if len(ids):
            pick = next_lessons(batch)
            rows = torch.stack([2 * pick, 2 * pick + 1], 1).flatten()
            s = _score(model, *_trim(ids[rows], mask[rows]))
            loss = -F.logsigmoid(beta * (s[0::2] - s[1::2] - before[pick])).mean()
        losses.append(loss.item())
        if keep:
            k = next_runs(reread)
            own = _score(model, *_trim(keep[0][k], keep[1][k]))
            loss = loss - weight * (own / keep[1][k].sum(1)).mean()  # per word, so long runs do not count more
        for g in opt.param_groups:
            g["lr"] = lr * (1 - step / steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    for b in model.blocks:
        for m in b.modules():
            if isinstance(m, Linear):
                m.merge_lora()
    return losses


def _trim(ids: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Nothing after the last judged word matters."""
    end = int(mask.sum(0).nonzero().max()) + 1
    return ids[:, :end], mask[:, :end]


def _shuffled(count: int, gen: torch.Generator):
    """Row numbers in random order, every row once before any comes again."""
    order = torch.zeros(0, dtype=torch.long)

    def take(n: int) -> torch.Tensor:
        nonlocal order
        n = min(n, count)
        while len(order) < n:
            order = torch.cat([order, torch.randperm(count, generator=gen)])
        out, order = order[:n], order[n:]
        return out

    return take
