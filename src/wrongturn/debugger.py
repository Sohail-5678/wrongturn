"""Play incidents, rewind them, and find the wrong turn, for any agent. Everything is logged in the store."""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor

from .agents import Agent
from .search import AFTER, BEFORE, NEUTRAL, Report, find_wrong_turn
from .store import Store
from .world import Run, make_incident, replay


class Debugger:
    """`parallel` is how many replays run at the same time. Only for agents that keep no memory, like ChatAgent."""

    def __init__(self, agent: Agent, store: Store, seed: int | None = None, parallel: int = 1):
        self.agent, self.store, self.rng, self.parallel = agent, store, random.Random(seed), parallel

    def _finish(self, run: Run, steps: list, note=None) -> bool:
        """Let the agent act until the run is over."""
        while run.outcome is None:
            command = self.agent.next(run.inc.alert, steps)
            reply = run.act(command)
            steps.append((command, reply))
            if note:
                note(command, reply)
        return run.success

    def play(self, seed: int, world: str = "tonight") -> str:
        """One incident from the start. Returns the run's id."""
        inc = make_incident(seed, world)
        run, name = Run(inc), self.store.open(seed, world, self.agent.name)
        self.store.add(name, "alert", dict(text=inc.alert))
        self._finish(run, [], lambda c, r: self.store.add(name, "step", dict(command=c, reply=r)))
        self.store.add(name, "end", dict(outcome=run.outcome))
        return name

    def _own(self, name: str) -> tuple[dict, list]:
        """A run and its steps. Only the agent that played a run can say how it would have gone on."""
        info, steps = self.store.run(name), self.store.steps(name)
        if info["agent"] != self.agent.name:
            raise ValueError(f"run {name} was played by {info['agent']}, so {self.agent.name} cannot replay it")
        if not steps:
            raise ValueError(f"run {name} has no steps")
        return info, steps

    def what_if(self, name: str, step: int, command: str) -> str:
        """Go back to a step, do something else there, and let the agent carry on. Returns the new run's id."""
        info, steps = self._own(name)
        if not 1 <= step <= len(steps):
            raise ValueError(f"run {name} has steps 1 to {len(steps)}")
        inc = make_incident(info["seed"], info["world"])
        kept = steps[: step - 1]
        run = replay(inc, [c for c, _ in kept])
        branch = self.store.open(info["seed"], info["world"], self.agent.name, name, step - 1)
        note = lambda c, r: self.store.add(branch, "step", dict(command=c, reply=r))  # noqa: E731
        reply = run.act(command)
        note(command, reply)
        self._finish(run, [*kept, (command, reply)], note)
        self.store.add(branch, "end", dict(outcome=run.outcome))
        return branch

    def replays(self, name: str, on_replay=None):
        """A function that replays a lost run from the steps it is given, with a different move at each.

        It says which replays won. Next to it comes what it has seen so far: step -> move -> [wins, tries].
        Replays only ever touch the simulated world, so nothing real is changed however often they run.
        """
        info, steps = self._own(name)
        inc = make_incident(info["seed"], info["world"])
        if replay(inc, [c for c, _ in steps]).success:
            raise ValueError(f"run {name} was solved, so it has no wrong turn")
        options: dict[int, list[tuple[str, float]]] = {}
        results: dict[int, dict[str, list[int]]] = {}

        def pick(step: int) -> str | None:
            if step not in options:
                options[step] = self.agent.others(inc.alert, steps[: step - 1], steps[step - 1][0])
            moves, weights = zip(*options[step], strict=True) if options[step] else ((None,), (1.0,))
            return self.rng.choices(moves, weights)[0]

        def finish(job: tuple[int, str | None]) -> bool:
            step, move = job
            if move is None:
                return False
            kept = steps[: step - 1]
            run = replay(inc, [c for c, _ in kept])
            return self._finish(run, [*kept, (move, run.act(move))])

        def replay_from(ask: list[int]) -> list[bool]:
            jobs = [(step, pick(step)) for step in ask]
            with ThreadPoolExecutor(self.parallel) as pool:
                won = list(pool.map(finish, jobs))
            for (step, move), win in zip(jobs, won, strict=True):
                if move:
                    seen = results.setdefault(step, {}).setdefault(move, [0, 0])
                    seen[0], seen[1] = seen[0] + win, seen[1] + 1
                if on_replay:
                    on_replay(step, move, win)
            return won

        return replay_from, results

    def find(
        self, name: str, budget: int = 64, sure: float = 0.95, on_replay=None
    ) -> tuple[Report, dict[str, list[int]]]:
        """Which step lost this run? Also returns how each other move did at that step: move -> [wins, tries]."""
        replay_from, results = self.replays(name, on_replay)
        steps, seed = len(self.store.steps(name)), self.rng.randrange(1 << 30)
        before = BEFORE if self.agent.name == "tiny" else NEUTRAL  # measured on the tiny model only
        report = find_wrong_turn(steps, replay_from, budget, sure, seed=seed, before=before, after=AFTER)
        self.store.add(name, "wrong turn", dict(step=report.step, sure=round(report.sure, 3), replays=report.replays))
        return report, results.get(report.step, {})
