"""Find the step where a run was lost, with as few replays as possible.

The question for each step: if the agent had done something else here, could it still have won?
Before the wrong turn the answer is "often". After it, "almost never". So the chance of saving
the run looks like a cliff, and the job is to find the edge.

Each replay is a noisy coin flip, so a plain binary search is not safe: one unlucky replay
would send it the wrong way for good. Instead we keep a probability for every possible edge,
update all of them after each replay (Bayes' rule), and always replay from the step that is
expected to teach us the most. We stop when one edge is likely enough.

This file needs nothing but the standard library and knows nothing about language models.
It only needs a function that replays from a step and says win or lose. How well it does depends on
the agent, see docs/RESULTS.md, parts 1b and 1c. The idea is known as noisy binary search.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from math import exp, log

# What we believe before seeing any replay, as (wins, losses) already "seen". BEFORE is fitted on 80 lost runs
# of our simulated world that no test uses: `python experiments/report.py fit`. For AFTER that fit runs to its
# limit, because no replay from there ever won, so it is set by hand to one in a thousand.
Belief = tuple[float, float]
BEFORE = (1.2, 0.95)  # before the wrong turn: about 56%, but it can be almost anything
AFTER = (0.05, 50.0)  # after it: practically never, because damage in that world is permanent
CAREFUL = (1.0, 20.0)  # after it, in a system nobody has measured: a hopeless replay may still win now and then
NEUTRAL = (1.0, 1.0)  # before it, with an agent nobody has measured: every chance is equally likely


class Search:
    """Belief about where the edge is. Edge k means: step k was the last one that could save the run.

    Edge 0 means no step could: the run was lost before the agent did anything.
    """

    def __init__(self, steps: int, before: Belief = BEFORE, after: Belief = AFTER):
        self.steps, self.before, self.after = steps, before, after
        self.wins = [0] * (steps + 1)
        self.losses = [0] * (steps + 1)
        self.score = [0.0] * (steps + 1)  # log probability of each edge, up to a constant

    def _chance(self, edge: int, step: int) -> float:
        """If the edge is here, how likely is a win when we replay from `step`?

        Each step is judged on its own replays only. Steps before the edge can have very different
        odds, and mixing them together made the search too sure of itself.
        """
        a, b = self.before if step <= edge else self.after
        return (a + self.wins[step]) / (a + b + self.wins[step] + self.losses[step])

    def record(self, step: int, win: bool) -> None:
        for edge in range(self.steps + 1):
            # if the wrong turn were here, how likely would a win be?
            p = self._chance(edge, step)
            self.score[edge] += log(p if win else 1 - p)
        (self.wins if win else self.losses)[step] += 1

    def belief(self) -> list[float]:
        top = max(self.score)
        w = [exp(s - top) for s in self.score]
        total = sum(w)
        return [x / total for x in w]

    @property
    def used(self) -> int:
        return sum(self.wins) + sum(self.losses)

    def report(self) -> Report:
        b = self.belief()
        at = max(range(self.steps + 1), key=lambda i: b[i])
        return Report(at, b[at], self.used, b, self.wins, self.losses)

    def next(self) -> int:
        """The step whose replay is expected to shrink our uncertainty the most."""
        now = self.belief()
        best, best_left = 1, float("inf")
        for step in range(1, self.steps + 1):
            p = [self._chance(edge, step) for edge in range(self.steps + 1)]
            win = sum(b * q for b, q in zip(now, p, strict=True))
            left = win * _entropy([b * q for b, q in zip(now, p, strict=True)])
            left += (1 - win) * _entropy([b * (1 - q) for b, q in zip(now, p, strict=True)])
            if left < best_left - 1e-12:
                best, best_left = step, left
        return best

    def next_batch(self, size: int, rng: random.Random) -> list[int]:
        """Several steps to replay in parallel. Imagine a likely result for each, then pick the next."""
        ghost = Search(self.steps, self.before, self.after)
        ghost.wins, ghost.losses, ghost.score = self.wins[:], self.losses[:], self.score[:]
        out = []
        for _ in range(size):
            step = ghost.next()
            out.append(step)
            p = sum(b * ghost._chance(e, step) for e, b in enumerate(ghost.belief()))
            ghost.record(step, rng.random() < p)
        return out


def _entropy(w: list[float]) -> float:
    total = sum(w)
    return -sum(x / total * log(x / total) for x in w if x > 0) if total > 0 else 0.0


@dataclass
class Report:
    step: int  # the wrong turn. 0 means no single step could have saved the run
    sure: float  # probability that this is the right step, given the replays
    replays: int
    belief: list[float]
    wins: list[int]
    losses: list[int]


def find_wrong_turn(
    steps: int,
    replay_from: Callable[[list[int]], list[bool]],
    budget: int = 64,
    sure: float = 0.95,
    batch: int = 4,
    seed: int = 0,
    before: Belief = BEFORE,
    after: Belief = CAREFUL,
) -> Report:
    """Replay a failed run from different steps until one step stands out as the wrong turn.

    It starts out careful, which is right for a system that nobody has measured. If you know that
    nothing can save a run after its wrong turn, pass `after=AFTER`. That halves the replays.
    With `after=AFTER` in a system where luck can still save it, the answers are often wrong.
    """
    search, rng = Search(steps, before, after), random.Random(seed)
    while search.used < budget and (not search.used or max(search.belief()) < sure):
        ask = search.next_batch(min(batch, budget - search.used), rng)
        for step, win in zip(ask, replay_from(ask), strict=True):
            search.record(step, win)
    return search.report()
