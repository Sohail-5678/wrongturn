"""Experiment 1: does the search find the step that really lost the run?

The truth comes from brute force. For every step of every failed run we make the agent do
something else there, 200 times, and let it play on. That gives the real chance of still
saving the run at each step. The search never sees those numbers. It gets its own fresh
replays, and far fewer of them.

  python experiments/find.py tune    fit what the search expects to see
  python experiments/find.py test    compare the search with simpler methods
"""

from __future__ import annotations

import json
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wrongturn.export import unpack  # noqa: E402
from wrongturn.moves import move_scores  # noqa: E402
from wrongturn.rescue import Rescue, replay  # noqa: E402
from wrongturn.rollout import attempt  # noqa: E402
from wrongturn.search import Search  # noqa: E402
from wrongturn.world import make_incident  # noqa: E402

SETS = {"tune": (10_000, 80), "test": (20_000, 200)}  # first seed, how many failed runs
TRUTH = 200  # replays per step for the brute-force answer
LONGEST = 128  # replays each method may use per failed run
WORKERS = 4


def load():
    """The model that ships with the package, so that every experiment runs on exactly what the page runs."""
    torch.set_num_threads(1)
    return unpack(ROOT / "src" / "wrongturn" / "data")


def failures(model, tok, first: int, count: int):
    """Let the agent play, with ordinary sampling, until it has lost `count` runs. Returns those, and the runs it won meanwhile."""
    lost, won, seed = [], [], first
    while len(lost) < count:
        for j in attempt(model, tok, [make_incident(s) for s in range(seed, seed + 200)], seed=seed):
            if len(lost) < count:
                (won if j.success else lost).append(j)
        seed += 200
    return lost, won


def spread(search: Search, rescue: Rescue, ask: list[int]):
    """One round of replays for a search. Kept as a generator so many runs share one big batch."""
    jobs = yield [(rescue, s, rescue.draw(s)) for s in ask]
    for s, j in zip(ask, jobs, strict=True):
        search.record(s, j.success)


def adaptive(rescue: Rescue, rng: random.Random, trail: list):
    search = Search(len(rescue.steps))
    while search.used < LONGEST:
        yield from spread(search, rescue, search.next_batch(4, rng))
        r = search.report()
        trail.append((r.replays, r.step, r.sure))


def even(rescue: Rescue, rng: random.Random, trail: list):
    """Same maths, but the replays are spread evenly over all steps instead of going where they teach most."""
    n = len(rescue.steps)
    search, order = Search(n), []
    while search.used < LONGEST:
        while len(order) < 4:
            order += rng.sample(range(1, n + 1), n)
        ask, order = order[:4], order[4:]
        yield from spread(search, rescue, ask)
        r = search.report()
        trail.append((r.replays, r.step, r.sure))


def bisect(rescue: Rescue, tries: int, trail: list):
    """What `git bisect` does: halve the range each time, and trust the answer. A win at any try counts as a win."""
    lo, hi, used = 0, len(rescue.steps), 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        jobs = yield [(rescue, mid, rescue.draw(mid)) for _ in range(tries)]
        used += tries
        if any(j.success for j in jobs):
            lo = mid
        else:
            hi = mid - 1
    trail.append((used, lo, 1.0))


def together(tasks, seed: int):
    """Run many generators side by side: collect what they ask for, replay it all at once, hand out the answers."""
    rng, open_ = random.Random(seed), [(t, next(t)) for t in tasks]
    while open_:
        jobs = replay([x for _, ask in open_ for x in ask], rng.randrange(1 << 30))
        at, still = 0, []
        for t, ask in open_:
            part, at = jobs[at : at + len(ask)], at + len(ask)
            try:
                still.append((t, t.send(part)))
            except StopIteration:
                pass
        open_ = still


def study(args):
    runs, part, seed = args
    model, tok = load()
    out = []
    fresh = [Rescue(model, tok, j.inc, j.steps, seed + i) for i, j in enumerate(runs)]
    for i, r in enumerate(fresh):
        n, tests = len(r.steps), [(r, s, r.draw(s)) for s in range(1, len(r.steps) + 1) for _ in range(TRUTH)]
        replay(tests, seed + i)
        own = [move_scores(model, tok, r.inc.alert, r.steps[:s], [r.steps[s][0]]).item() for s in range(n)]
        out.append(dict(
            seed=r.inc.seed, steps=r.steps, outcome=runs[i].outcome, root=r.inc.root, fault=r.inc.fault,
            wins=[sum(o.wins for o in r.at(s)) for s in range(1, n + 1)],
            options=[[(o.move, round(o.chance, 4), o.wins, o.tries) for o in r.at(s)] for s in range(1, n + 1)],
            own=[round(x, 4) for x in own], methods={},
        ))  # fmt: skip
    if part == "test":
        for name in ("search", "even", "bisect1", "bisect3", "bisect5", "bisect9"):
            tasks, rng = [], random.Random(seed + len(name))
            for i, j in enumerate(runs):
                r, trail = Rescue(model, tok, j.inc, j.steps, seed + 1000 + i), []
                r.options = {s: [type(o)(o.move, o.chance) for o in v] for s, v in fresh[i].options.items()}
                out[i]["methods"][name] = trail
                tasks.append(adaptive(r, rng, trail) if name == "search" else even(r, rng, trail) if name == "even"
                             else bisect(r, int(name[6:]), trail))  # fmt: skip
            together(tasks, seed + len(name))
    return out


def main() -> None:
    part = sys.argv[1]
    start, (first, count) = time.time(), SETS[part]
    model, tok = load()
    runs, won = failures(model, tok, first, count)
    print(f"{len(runs)} failed runs, {len(won)} won meanwhile, {time.time() - start:.0f}s", flush=True)
    parts = [(runs[w :: WORKERS * 4], part, 7 * w + 1) for w in range(WORKERS * 4)]
    with get_context("spawn").Pool(WORKERS) as pool:
        done = []
        for chunk in pool.imap(study, parts):
            done += chunk
            print(f"{len(done)}/{count} studied, {time.time() - start:.0f}s", flush=True)
    done.sort(key=lambda r: r["seed"])
    out = ROOT / "results" / "raw" / f"find_{part}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(truth_replays=TRUTH, runs=done)))
    print(f"wrote {out} after {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
