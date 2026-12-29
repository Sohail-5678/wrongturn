"""When does the search stop working? Three simulations, because our own world is too clear-cut to show it.

In our world, damage is permanent, so no replay from after the wrong turn ever wins. The first simulation
takes the real chances from the test runs and lets those hopeless replays win now and then. The second one
makes the agent weaker, so that even a good move rarely saves the run. The third one asks what the search
should expect of an agent in our world that nobody has measured. No language model is involved.

  python experiments/softer.py     about a minute on four cores
"""

from __future__ import annotations

import json
import random
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
from report import RAW, truth  # noqa: E402

from wrongturn.search import AFTER, BEFORE, CAREFUL, NEUTRAL, Search, find_wrong_turn  # noqa: E402

LUCK, REPEATS = (0.0, 0.02, 0.05, 0.08), 10
TRIES, NEEDED = (1, 3, 5, 9, 15, 21), (1, 2, 3, 4, 5, 6)  # every halving that costs at most as much as our budget
SAVED, BUDGETS, STEPS, WEAK_RUNS = (0.2, 0.3, 0.4, 0.6, 0.8), (64, 256), 10, 1000
STARTS, UNKNOWN = dict(tuned=BEFORE, neutral=NEUTRAL), (0.1, 0.15, 0.2, 0.3, 0.5)


def halving(steps: int, replay, tries: int, needed: int) -> tuple[int, int]:
    """Like `git bisect`: `needed` wins out of `tries` mean that this step could still save the run."""
    lo, hi, used = 0, steps, 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        won, used = sum(replay([mid] * tries)), used + tries
        lo, hi = (mid, hi) if won >= needed else (lo, mid - 1)
    return lo, used


def evenly(steps: int, replay, budget: int = 64) -> tuple[int, int]:
    """The careful beliefs, but every step gets the same number of replays."""
    search, asked = Search(steps, BEFORE, CAREFUL), [1 + i % steps for i in range(budget)]
    for step, win in zip(asked, replay(asked), strict=True):
        search.record(step, win)
    return search.report().step, budget


def ours(steps: int, replay, after: tuple[float, float], seed: int) -> tuple[int, int]:
    r = find_wrong_turn(steps, replay, seed=seed, after=after)
    return r.step, r.replays


def lucky(job: tuple[float, int]) -> dict:
    """How often is each method right if a hopeless replay wins with this chance?"""
    luck, seed = job
    data, rng, rows = json.loads((RAW / "find_test.json").read_text()), random.Random(seed), {}
    n = data["truth_replays"]
    for run in data["runs"]:
        edge, steps = truth(run, n), len(run["wins"])
        chance = [w / n if s <= edge else luck for s, w in enumerate(run["wins"], 1)]
        replay = lambda asked, c=chance: [rng.random() < c[s - 1] for s in asked]  # noqa: B023, E731
        methods = {
            "search, beliefs of our world": partial(ours, after=AFTER, seed=seed),
            "search, careful beliefs": partial(ours, after=CAREFUL, seed=seed),
            "evenly spread, careful beliefs": evenly,
        }
        for tries in TRIES:
            for needed in (k for k in NEEDED if k <= tries):
                methods[f"halving, {tries} each, {needed} must win"] = partial(halving, tries=tries, needed=needed)
        for name, method in methods.items():
            step, used = method(steps, replay)
            right, total, spent = rows.get(name, (0, 0, 0))
            rows[name] = (right + (step == edge), total + 1, spent + used)
    return rows


def weak(job: tuple[float, int]) -> dict:
    """The default search on an agent that saves this share of replays up to the wrong turn, and none after it."""
    saved, budget = job
    right = nowhere = replays = sure = reached = reached_right = 0
    for seed in range(WEAK_RUNS):
        rng, edge = random.Random(seed), 1 + seed % STEPS
        replay = lambda asked, r=rng, e=edge: [s <= e and r.random() < saved for s in asked]  # noqa: E731
        r = find_wrong_turn(STEPS, replay, budget=budget, seed=seed)
        right, nowhere = right + (r.step == edge), nowhere + (r.step == 0)
        replays, sure = replays + r.replays, sure + r.sure
        if r.sure >= 0.95:
            reached, reached_right = reached + 1, reached_right + (r.step == edge)
    return dict(saved=saved, budget=budget, right=right / WEAK_RUNS, nowhere=nowhere / WEAK_RUNS,
                sure=sure / WEAK_RUNS, replays=replays / WEAK_RUNS, reached=reached, reached_right=reached_right)  # fmt: skip


def unknown(job: tuple[str, float]) -> dict:
    """An agent in our world that saves this share of replays up to the wrong turn. Some of its runs have none."""
    name, saved = job
    right = reached = reached_right = replays = 0
    for seed in range(WEAK_RUNS):
        rng, edge = random.Random(seed), seed % (STEPS + 1)  # 0: whatever it changes, it loses
        replay = lambda asked, r=rng, e=edge: [s <= e and r.random() < saved for s in asked]  # noqa: E731
        r = find_wrong_turn(STEPS, replay, seed=seed, before=STARTS[name], after=AFTER)
        right, replays = right + (r.step == edge), replays + r.replays
        if r.sure >= 0.95:
            reached, reached_right = reached + 1, reached_right + (r.step == edge)
    return dict(start=name, saved=saved, right=right / WEAK_RUNS, replays=replays / WEAK_RUNS,
                reached=reached, reached_right=reached_right)  # fmt: skip


if __name__ == "__main__":
    with Pool(4) as pool:
        parts = pool.map(lucky, [(luck, seed) for luck in LUCK for seed in range(REPEATS)], 1)
        rare = pool.map(weak, [(s, b) for s in SAVED for b in BUDGETS], 1)
        starts = pool.map(unknown, [(name, s) for name in STARTS for s in UNKNOWN], 1)
    luck = {}
    for i, x in enumerate(LUCK):
        mine = parts[i * REPEATS : (i + 1) * REPEATS]
        sums = {name: [sum(p[name][k] for p in mine) for k in range(3)] for name in mine[0]}
        luck[str(x)] = {name: dict(right=r / t, replays=s / t) for name, (r, t, s) in sums.items()}
    # halving gets the benefit of hindsight: for each number of tries, the limit that worked best over all levels
    best = {}
    for tries in TRIES:
        names = [n for n in luck["0.0"] if n.startswith(f"halving, {tries} each")]
        best[tries] = max(names, key=lambda n: sum(luck[str(x)][n]["right"] for x in LUCK))
    out = dict(luck=luck, halving=[best[t] for t in TRIES], weak=rare, unknown=starts)
    (ROOT / "results" / "softer.json").write_text(json.dumps(out, indent=1))

    print(f"{'chance to win by luck after the wrong turn':46}" + "".join(f"{x:>16.0%}" for x in LUCK))
    for name in [n for n in luck["0.0"] if not n.startswith("halving") or n in best.values()]:
        print(f"{name:46}" + "".join(f"{c['right']:>10.1%} ({c['replays']:.0f})" for c in (luck[str(x)][name] for x in LUCK)))  # fmt: skip
    print("\nan agent that saves few replays, default search")
    for r in rare:
        print("  saves {saved:.0%}, budget {budget}: right {right:.1%}, claims {sure:.0%}, says no step {nowhere:.0%}, {replays:.0f} replays, reached 95% in {reached}, right in {reached_right} of those".format(**r))  # fmt: skip
    print("\nwhat to expect of an agent that nobody has measured, in our world")
    for r in starts:
        print("  {start:7} start, saves {saved:.0%}: right {right:.1%}, {replays:.0f} replays, reached 95% in {reached}, right in {reached_right} of those".format(**r))  # fmt: skip
