"""How good is the model? Success in both worlds, with ordinary sampling and with temperature 0.

python experiments/score.py
"""

from __future__ import annotations

import sys
from multiprocessing import get_context
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parents[1] / "src"), str(Path(__file__).parent)]
from find import load  # noqa: E402
from report import interval  # noqa: E402

from wrongturn.rollout import attempt  # noqa: E402
from wrongturn.world import make_incident, replay  # noqa: E402

RUNS = 1000
NIGHT = [*range(60_000, 60_060)] * 20  # the 60 incidents that experiment 3 gives to an ordinary language model


def score(args) -> str:
    name, world, temperature, seeds = args
    model, tok = load()
    jobs = attempt(model, tok, [make_incident(s, world) for s in seeds], temperature=temperature)
    n, wins = len(jobs), sum(j.success for j in jobs)
    broke = sum(bool(replay(j.inc, [c for c, _ in j.steps]).harmed) for j in jobs)
    low, high = interval(wins, n)
    return f"{name:26} solved {wins / n:.1%} (95% interval {low:.1%} to {high:.1%}), broke a healthy service in {broke / n:.1%}"


if __name__ == "__main__":
    todo = [(f"{w}, temperature {t:g}", w, t, range(RUNS)) for w in ("textbook", "tonight") for t in (1.0, 0.0)]
    todo.append(("experiment 3, 20 tries each", "tonight", 1.0, NIGHT))
    with get_context("spawn").Pool(4) as pool:
        print(*pool.map(score, todo), sep="\n")
