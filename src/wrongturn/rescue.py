"""Rewind failed runs, make the agent do something else at one step, and see if it wins.

This is the bridge between the search (which knows nothing about agents) and the agent.
Many failed runs are handled side by side, because replays are much faster in big batches.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .learn import Lesson
from .model import GPT
from .moves import move_scores, possible_moves
from .rollout import Job, play
from .search import Report, Search
from .tokenizer import Tokenizer
from .world import Incident

OPTIONS = 6  # how many other moves to consider at each step


@dataclass
class Option:
    move: str
    chance: float  # how likely the agent was to pick it
    wins: int = 0
    tries: int = 0

    @property
    def rate(self) -> float:
        """Success rate, pulled a little toward one in three, so one lucky replay does not decide."""
        return (self.wins + 1) / (self.tries + 3)


class Rescue:
    """Everything known about how one failed run could have gone differently."""

    def __init__(self, model: GPT, tok: Tokenizer, inc: Incident, steps, seed: int = 0, temperature: float = 1.0):
        self.model, self.tok, self.inc, self.steps = model, tok, inc, steps
        self.rng, self.temperature = random.Random(seed), temperature
        self.options: dict[int, list[Option]] = {}

    def at(self, step: int) -> list[Option]:
        """The most likely other moves at this step (steps count from 1)."""
        if step not in self.options:
            before, taken = self.steps[: step - 1], self.steps[step - 1][0]
            moves = [m for m in possible_moves(self.inc.alert, before) if m != taken]
            p = move_scores(self.model, self.tok, self.inc.alert, before, moves).exp().tolist()
            top = sorted(zip(p, moves, strict=True), reverse=True)[:OPTIONS]
            self.options[step] = [Option(m, c) for c, m in top]
        return self.options[step]

    def draw(self, step: int) -> Option:
        """Pick another move. Likely ones come up more often, but unlikely ones get a real chance too."""
        options = self.at(step)
        return self.rng.choices(options, [o.chance**0.5 + 1e-9 for o in options])[0]

    def promising(self, step: int) -> Option:
        """Thompson sampling: pick the option that looks best after one random draw from what we believe."""
        return max(self.at(step), key=lambda o: self.rng.betavariate(1 + o.wins, 1 + o.tries - o.wins))

    def best(self, step: int) -> Option:
        return max(self.at(step), key=lambda o: (o.rate, o.chance))


def replay(tests: list[tuple[Rescue, int, Option]], seed: int = 0) -> list[Job]:
    """Rewind each run to its step, take the other move, and let the agent play on by itself."""
    if not tests:
        return []
    jobs = [Job(r.inc, r.steps[: step - 1], option.move) for r, step, option in tests]
    first = tests[0][0]
    play(first.model, first.tok, jobs, first.temperature, seed=seed)
    for (_, _, option), job in zip(tests, jobs, strict=True):
        option.tries += 1
        option.wins += job.success
    return jobs


def find_wrong_turns(rescues: list[Rescue], budget: int = 64, sure: float = 0.95, batch: int = 4, seed: int = 0) -> list[Report]:  # fmt: skip
    """The search from search.py, run on many failed runs at once."""
    searches, rng = [Search(len(r.steps)) for r in rescues], random.Random(seed)
    waiting = list(range(len(rescues)))
    while waiting:
        asks = [
            (i, step) for i in waiting for step in searches[i].next_batch(min(batch, budget - searches[i].used), rng)
        ]
        jobs = replay([(rescues[i], step, rescues[i].draw(step)) for i, step in asks], rng.randrange(1 << 30))
        for (i, step), job in zip(asks, jobs, strict=True):
            searches[i].record(step, job.success)
        waiting = [i for i in waiting if searches[i].used < budget and max(searches[i].belief()) < sure]
    return [s.report() for s in searches]


GOOD_MOVE = 0.5  # a lesson needs a move that wins more often than not


def find_better_moves(rescues: list[Rescue], steps: list[int], budget: int = 24, batch: int = 4, seed: int = 0) -> list[Option]:  # fmt: skip
    """Which other move works best at each run's chosen step? Replays go to the moves that still look good."""
    rng = random.Random(seed)
    for _ in range(0, budget, batch):
        tests = [(r, s, r.promising(s)) for r, s in zip(rescues, steps, strict=True) if s for _ in range(batch)]
        replay(tests, rng.randrange(1 << 30))
    return [r.best(s) if s else Option("", 0) for r, s in zip(rescues, steps, strict=True)]


def lessons_from(rescues: list[Rescue], steps: list[int], better: list[Option]) -> list[Lesson]:
    """The moments worth learning from: a step, the move made there, and a move that usually works."""
    return [
        Lesson(r.inc.alert, r.steps[: s - 1], o.move, r.steps[s - 1][0])
        for r, s, o in zip(rescues, steps, better, strict=True)
        if s and o.rate > GOOD_MOVE
    ]
