"""Run many copies of the agent at once.

Finding a wrong turn needs dozens of replays per failure, and checking the method needs
hundreds of thousands. So all replays move in lockstep: every sequence feeds one token per
tick, either a token it was given (a tool reply) or one it samples itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .model import GPT
from .tokenizer import ACT, END, OBS, Tokenizer
from .transcript import MAX_COMMAND, prompt
from .world import Incident, Run, replay


@dataclass
class Job:
    """One replay: an incident, the steps to keep, and optionally a forced next command."""

    inc: Incident
    keep: list[tuple[str, str]] = field(default_factory=list)
    move: str | None = None
    steps: list[tuple[str, str]] = field(default_factory=list)  # filled in: the full run
    success: bool = False
    outcome: str = ""


@torch.no_grad()
def play(model: GPT, tok: Tokenizer, jobs: list[Job], temperature: float = 1.0, seed: int = 0, batch: int = 512) -> list[Job]:  # fmt: skip
    """Finish every job. The model acts on its own after the kept steps and the forced move."""
    gen = torch.Generator().manual_seed(seed)
    order = sorted(range(len(jobs)), key=lambda i: len(jobs[i].keep))  # similar lengths together
    for at in range(0, len(jobs), batch):
        _play_batch(model, tok, [jobs[i] for i in order[at : at + batch]], temperature, gen)
    return jobs


def _play_batch(model, tok, jobs, temperature, gen):
    n = len(jobs)
    runs: list[Run] = []
    queue: list[list[int]] = []  # tokens each sequence still has to read
    for j in jobs:
        run, j.steps = replay(j.inc, [c for c, _ in j.keep]), list(j.keep)
        if j.move is not None and run.outcome is None:
            j.steps.append((j.move, run.act(j.move)))
        runs.append(run)
        queue.append(prompt(tok, j.inc.alert, j.steps) if run.outcome is None else [])

    live = [i for i in range(n) if queue[i]]  # which job each row is playing
    if live:
        cache = model.cache(len(live))
        last = torch.tensor([len(queue[i]) for i in live])
        heads = torch.zeros(len(live), int(last.max()), dtype=torch.long)
        for row, i in enumerate(live):
            heads[row, : len(queue[i])] = torch.tensor(queue[i])
        logits, pos = _read(model, heads, last, cache), last.clone()  # read the history in one go
        pending: list[list[int]] = [[] for _ in live]
        words: list[list[int]] = [[] for _ in live]
        tokens = torch.zeros(len(live), dtype=torch.long)
        open_rows = list(range(len(live)))
        while open_rows:
            drawn = _sample(logits, temperature, gen).tolist()
            still = []
            for row in open_rows:
                if pending[row]:
                    tokens[row] = pending[row].pop(0)
                    still.append(row)
                    continue
                t, run = drawn[row], runs[live[row]]
                if t in (OBS, END) or len(words[row]) >= MAX_COMMAND:
                    command = tok.decode(words[row])
                    reply = run.act(command)
                    jobs[live[row]].steps.append((command, reply))
                    if run.outcome is not None:
                        continue  # this row is finished
                    words[row], pending[row], tokens[row] = [], [*tok.encode(reply), ACT], OBS
                else:
                    words[row].append(t)
                    tokens[row] = t
                still.append(row)
            open_rows = still
            if open_rows and len(open_rows) < 0.6 * len(live):  # many rows are finished: close the gaps
                k = torch.tensor(open_rows)
                live, tokens, pos = [live[r] for r in open_rows], tokens[k], pos[k]
                pending, words = [pending[r] for r in open_rows], [words[r] for r in open_rows]
                cache, open_rows = cache[:, :, k], list(range(len(k)))
            if open_rows:
                logits = model.step(tokens, pos, cache)
                moving = torch.zeros(len(live), dtype=torch.long)
                moving[open_rows] = 1
                pos += moving
    for j, run in zip(jobs, runs, strict=True):
        j.success, j.outcome = run.success, run.outcome or ""


def _read(model: GPT, ids: torch.Tensor, length: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
    """Run whole prompts at once and fill the cache. Returns the scores after each prompt's last token."""
    from .model import F, norm, rotate

    n = ids.shape[1]
    x, cos, sin = model.embed(ids), model.cos[:n], model.sin[:n]
    for i, b in enumerate(model.blocks):
        h = norm(x)
        q, k, v = rotate(b.split(b.q(h)), cos, sin), rotate(b.split(b.k(h)), cos, sin), b.split(b.v(h))
        cache[i, 0, :, :, :n], cache[i, 1, :, :, :n] = k, v
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + b.o(y.transpose(1, 2).flatten(-2))
        x = x + b.down(F.relu(b.up(norm(x))).square())
    return model.head(norm(x[torch.arange(len(ids)), length - 1]))


def _sample(logits: torch.Tensor, temperature: float, gen) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(-1)
    return torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=gen)[:, 0]


def attempt(model: GPT, tok: Tokenizer, incidents: list[Incident], **kw) -> list[Job]:
    """Run the agent once on each incident, from the start."""
    return play(model, tok, [Job(i) for i in incidents], **kw)


def success_rate(jobs: list[Job]) -> float:
    return sum(j.success for j in jobs) / max(1, len(jobs))
