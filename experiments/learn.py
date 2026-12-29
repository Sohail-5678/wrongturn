"""Experiment 2: does it matter which step the model learns from?

Every rule gets the same failed runs. It picks a step, looks for a better move there, and
makes a lesson out of it. Then the same model learns from those lessons, always with the same
number of training steps, and is tested on incidents that nothing here has used before. There
is luck in training and in testing, so every rule is trained twelve times, each time with other
failed runs and other test incidents.

  python experiments/learn.py collect    make the lessons for every rule
  python experiments/learn.py tune       choose how much to reread won runs, on incidents used for nothing else
  python experiments/learn.py test       train and test every rule
  python experiments/learn.py why        look at the training that went wrong when it learned from mistakes alone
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
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
from find import failures, load  # noqa: E402

from wrongturn.learn import Lesson, dpo, encode, encode_runs  # noqa: E402
from wrongturn.rescue import GOOD_MOVE, Rescue, find_better_moves, find_wrong_turns  # noqa: E402
from wrongturn.rollout import attempt, success_rate  # noqa: E402
from wrongturn.world import make_incident  # noqa: E402

FIRST, COUNT, WORKERS = 40_000, 400, 4  # failed runs to learn from
RULES = ("wrong turn", "step before", "both", "random step", "every step", "whole run")
RAW = ROOT / "results" / "raw"
SEEDS = range(12)
# what to train: (rule, failed runs, weight of the won runs, seed)
PLANS = {
    "tune": [("wrong turn", n, w, s) for s in range(3) for n in (200, 100) for w in (0.0, 0.3, 1.0, 3.0)]
    + [(r, 100, 1.0, s) for s in range(3) for r in ("step before", "both")],
    # every rule with and without won runs, because their weight was chosen for the wrong turn only
    "test": [("before", 0, 0.0, s) for s in SEEDS]
    + [(r, 100, w, s) for s in SEEDS for r in RULES for w in (1.0, 0.0)]
    + [("won runs only", 100, 1.0, s) for s in SEEDS]
    + [("wrong turn", 34, 1.0, s) for s in SEEDS],  # gives about as many lessons as a random step in 100 runs
}


def first_test(part: str, seed: int) -> int:
    """Where the test incidents of this training start. Nothing else uses these ranges."""
    return 7000 if part == "tune" else 100_000 + 1000 * seed


def lessons(args):
    """For each failed run and each rule: the step it picked, the better move found there, and the replays used."""
    runs, seed = args
    model, tok = load()
    rng, out = random.Random(seed), [dict(seed=j.inc.seed, alert=j.inc.alert, steps=j.steps, rules={}) for j in runs]

    def ask(rule: str, steps: list[int], spent: list[int]) -> None:
        rescues = [Rescue(model, tok, j.inc, j.steps, seed + 31 * i + len(rule)) for i, j in enumerate(runs)]
        better = find_better_moves(rescues, steps, seed=seed)
        for o, step, option, used in zip(out, steps, better, spent, strict=True):
            good = step > 0 and option.rate > GOOD_MOVE
            o["rules"].setdefault(rule, []).append(
                dict(step=step, better=option.move if good else None, replays=used + (24 if step else 0))
            )

    found = find_wrong_turns([Rescue(model, tok, j.inc, j.steps, seed + i) for i, j in enumerate(runs)], seed=seed)
    ask("wrong turn", [f.step for f in found], [f.replays for f in found])
    ask("random step", [rng.randint(1, len(j.steps)) for j in runs], [0] * len(runs))
    ask("last step", [len(j.steps) for j in runs], [0] * len(runs))  # only to show that there is nothing to learn
    for s in range(1, 11):
        ask("every step", [s if s <= len(j.steps) else 0 for j in runs], [0] * len(runs))
    wins: dict[int, list] = {}  # whole runs: try the same incident again from the start until one try works
    for turn in range(16):
        left = [j.inc for j in runs if j.inc.seed not in wins]
        for j in attempt(model, tok, [i for i in left for _ in range(4)], seed=seed + turn) if left else []:
            if j.success:
                wins.setdefault(j.inc.seed, (j.steps, 4 * (turn + 1)))
    for o in out:
        steps, used = wins.get(o["seed"], (None, 64))
        o["rules"]["whole run"] = [dict(step=None, better=steps, replays=used)]
    return out


def picks(run: dict, rule: str) -> list[dict]:
    """The moments this rule learns from. "both" is the wrong turn and the step before it, "won runs only" has no lessons."""
    if rule == "won runs only":
        return []
    if rule not in ("step before", "both"):
        return run["rules"][rule]
    turn = run["rules"]["wrong turn"][0]
    earlier = run["rules"]["every step"][turn["step"] - 2 : turn["step"] - 1] if turn["step"] > 1 else []
    if rule == "both":
        return [turn, *earlier]
    return [dict(step=0, better=None, replays=turn["replays"] - (24 if turn["step"] else 0)), *earlier]


def pairs(tok, runs, rule: str):
    """Token rows for training: better, worse, better, worse, ... Empty if the rule found no better move anywhere."""
    if rule == "whole run":
        found = [r for r in runs if r["rules"][rule][0]["better"]]
        return encode_runs(tok, [(r["alert"], x) for r in found for x in (r["rules"][rule][0]["better"], r["steps"])])
    found = [
        Lesson(r["alert"], r["steps"][: x["step"] - 1], x["better"], r["steps"][x["step"] - 1][0])
        for r in runs for x in picks(r, rule) if x["better"]
    ]  # fmt: skip
    return encode(tok, found) if found else (torch.zeros(0, 1), torch.zeros(0, 1))


def score(model, tok, first: int = 0) -> dict:
    """Success on incidents nobody has trained on."""
    unseen = [make_incident(first + s) for s in range(1000)]
    book = [make_incident(first + s, "textbook") for s in range(500)]
    return dict(
        tonight=success_rate(attempt(model, tok, unseen, seed=1)),
        textbook=success_rate(attempt(model, tok, book, seed=2)),
        tonight_greedy=success_rate(attempt(model, tok, unseen[:500], temperature=0)),
    )


def train(rule: str, size: int, weight: float, seed: int):
    """A fresh copy of the model, trained by one rule, and what that took."""
    model, tok = load()
    cost = dict(lessons=0, replays=0)
    if rule != "before":
        lost, won = json.loads((RAW / "lessons.json").read_text()), json.loads((RAW / "won.json").read_text())
        lost, won = random.Random(seed).sample(lost, size), random.Random(seed).sample(won, max(size, 100))
        ids, mask = pairs(tok, lost, rule)
        dpo(model, ids, mask, keep=encode_runs(tok, won) if weight else None, weight=weight, seed=seed)
        cost = dict(lessons=len(ids) // 2, replays=sum(x["replays"] for r in lost for x in picks(r, rule)))
    return model.eval(), tok, cost


def trial(args) -> dict:
    how, first = args
    model, tok, cost = train(*how)
    return dict(zip(("rule", "size", "weight", "seed"), how, strict=True)) | cost | score(model, tok, first)


def habits(args) -> dict:
    """What does this agent do when a bad release is the cause, so that undoing it is the right fix?"""
    name, how = args
    model, tok, _ = train(*how)
    jobs = attempt(model, tok, [make_incident(7000 + s) for s in range(1000)], seed=1)
    jobs = [j for j in jobs if j.inc.fault == "deploy"]
    undone = [[c.split()[1] for c, _ in j.steps if c.startswith("rollback ")] for j in jobs]
    early = [
        not j.success and j.steps[-1][0] == "close" and set(u) <= {*j.inc.safe}
        for j, u in zip(jobs, undone, strict=True)
    ]
    share = lambda x: sum(map(bool, x)) / len(jobs)  # noqa: E731
    return dict(
        agent=name,
        incidents=len(jobs),
        won=success_rate(jobs),
        undid_a_release=share(undone),
        closed_unfixed=share(early),
    )


def main() -> None:
    part, start = sys.argv[1], time.time()
    RAW.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(WORKERS) as pool:
        if part == "collect":
            model, tok = load()
            lost, won = failures(model, tok, FIRST, COUNT)
            (RAW / "won.json").write_text(json.dumps([(j.inc.alert, j.steps) for j in won]))
            done = []
            for chunk in pool.imap(lessons, [(lost[w :: WORKERS * 4], 1000 + w) for w in range(WORKERS * 4)]):
                done += chunk
                print(f"{len(done)}/{COUNT} runs, {time.time() - start:.0f}s", flush=True)
            (RAW / "lessons.json").write_text(json.dumps(sorted(done, key=lambda r: r["seed"])))
            return
        if part == "why":
            agents = [("before", ("before", 0, 0.0, 0)), ("mistakes only", ("wrong turn", 200, 0.0, 1)),
                      ("with won runs", ("wrong turn", 200, 1.0, 1))]  # fmt: skip
            rows = pool.map(habits, agents)
            (RAW / "learn_why.json").write_text(json.dumps(rows))
            print(*rows, sep="\n")
            return
        out = RAW / ("learn.json" if part == "test" else f"learn_{part}.json")
        rows = json.loads(out.read_text()) if out.exists() else []  # go on where it stopped
        done = {(r["rule"], r["size"], r["weight"], r["seed"]) for r in rows}
        plan = [(how, first_test(part, how[3])) for how in PLANS[part] if how not in done]
        for row in pool.imap_unordered(trial, plan):
            rows.append(row)
            print(json.dumps(row), f"{time.time() - start:.0f}s", flush=True)
            out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
