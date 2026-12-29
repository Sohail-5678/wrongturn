"""Turn the raw experiment files into the numbers shown in the docs and on the page.

python experiments/report.py fit      print the best starting beliefs for the search, from the tuning runs
python experiments/report.py          write results/summary.json
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wrongturn.search import AFTER, NEUTRAL, Report, Search, find_wrong_turn  # noqa: E402

RAW = ROOT / "results" / "raw"
SAVABLE = 0.10  # a step counts as "could still save the run" if at least 1 in 10 replays from it win


def truth(run: dict, n: int) -> int:
    """The wrong turn, from brute force: the last step where doing something else could still save the run."""
    return max((s for s, w in enumerate(run["wins"], 1) if w / n >= SAVABLE), default=0)


def interval(hits: float, n: int) -> tuple[float, float]:
    """95% Wilson interval for a share."""
    if not n:
        return 0.0, 1.0
    p, z = hits / n, 1.96
    middle, half = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (middle - half) / (1 + z * z / n), (middle + half) / (1 + z * z / n)


def simulate(runs: list[dict], answer: list[int], n: int, repeats: int = 20) -> float:
    """How often is the search right if luck falls differently? The same runs, with the measured chances and new dice."""
    right = 0
    for seed in range(repeats):
        rng = random.Random(seed)
        for r, a in zip(runs, answer, strict=True):
            replay = lambda asked, w=r["wins"]: [rng.random() < w[s - 1] / n for s in asked]  # noqa: B023, E731
            right += find_wrong_turn(len(r["steps"]), replay, seed=seed, after=AFTER).step == a
    return right / (repeats * len(runs))


def cliff(runs: list[dict], answer: list[int], n: int) -> dict:
    """The chance of saving a run, with all runs lined up at their wrong turn."""
    at, single = defaultdict(list), []
    for r, a in zip(runs, answer, strict=True):
        if a:
            points = [(s - a, w / n) for s, w in enumerate(r["wins"], 1) if -4 <= s - a <= 5]
            single.append(points)
            for x, y in points:
                at[x].append(y)
    mean = [dict(x=x, y=sum(v) / len(v), runs=len(v)) for x, v in sorted(at.items()) if len(v) >= 15]
    reach = {m["x"] for m in mean}
    return dict(mean=mean, single=[[(x, round(y, 3)) for x, y in p if x in reach] for p in single[:60]])


def fit() -> None:
    from scipy.optimize import minimize
    from scipy.special import betaln

    data = json.loads((RAW / "find_tune.json").read_text())
    n, groups = data["truth_replays"], {"BEFORE": [], "AFTER": []}
    for r in data["runs"]:
        edge = truth(r, n)
        for s, w in enumerate(r["wins"], 1):
            groups["BEFORE" if s <= edge else "AFTER"].append(w)
    for name, wins in groups.items():
        loss = lambda x: -sum(betaln(x[0] + w, x[1] + n - w) - betaln(*x) for w in wins)  # noqa: B023, E731
        best = minimize(loss, [1, 2], bounds=[(0.02, 50)] * 2, method="L-BFGS-B")
        a, b = best.x
        print(f"{name} = ({a:.2f}, {b:.2f})   mean {a / (a + b):.1%}, from {len(wins)} steps")
    edges = [truth(r, n) for r in data["runs"]]
    print("runs per answer:", {e: edges.count(e) for e in sorted(set(edges))})


def find_summary() -> dict:
    data = json.loads((RAW / "find_test.json").read_text())
    n, runs = data["truth_replays"], data["runs"]
    answer = [truth(r, n) for r in runs]

    def right(guesses: list[int]) -> dict:
        hits = sum(g == a for g, a in zip(guesses, answer, strict=True))
        near = sum(abs(g - a) <= 1 for g, a in zip(guesses, answer, strict=True))
        return dict(
            right=hits / len(runs),
            near=near / len(runs),
            low=interval(hits, len(runs))[0],
            high=interval(hits, len(runs))[1],
        )

    def stop(trail: list, sure: float = 0.95, budget: int = 64) -> list:
        """What the search says if it stops at 95% or when the budget is gone."""
        return next((x for x in trail if x[2] >= sure or x[0] >= budget), trail[-1])

    out = dict(runs=len(runs), truth_replays=n, savable=SAVABLE, curves={}, methods=[])
    for name in ("search", "even"):
        trails = [r["methods"][name] for r in runs]
        out["curves"][name] = [
            dict(replays=trails[0][i][0], **right([t[i][1] for t in trails])) for i in range(len(trails[0]))
        ]
    ends = [stop(r["methods"]["search"]) for r in runs]
    out["search"] = dict(
        replays=sum(e[0] for e in ends) / len(ends),
        sure=sum(e[2] >= 0.95 for e in ends) / len(ends),
        **right([e[1] for e in ends]),
    )
    said = defaultdict(list)
    for r, a in zip(runs, answer, strict=True):
        trail = r["methods"]["search"]
        for used, step, sure in trail[: trail.index(stop(trail)) + 1]:  # only what it said before it stopped
            said[min(9, int(sure * 10))].append((sure, step == a, used))
    out["calibration"] = [
        dict(said=sum(x[0] for x in v) / len(v), right=sum(x[1] for x in v) / len(v), count=len(v))
        for _, v in sorted(said.items())
    ]
    for k in (1, 3, 5, 9):
        t = [r["methods"][f"bisect{k}"][-1] for r in runs]
        out["methods"].append(
            dict(
                name=f"halving, {k} replay{'s' * (k > 1)} each",
                replays=sum(x[0] for x in t) / len(t),
                **right([x[1] for x in t]),
            )
        )
    changes = ("rollback", "restart", "scale", "renew", "page", "close")
    first_change = [
        next((s for s, (c, _) in enumerate(r["steps"], 1) if c.split()[0] in changes), len(r["steps"])) for r in runs
    ]
    rng = random.Random(0)
    out["methods"] += [
        dict(name="last step", replays=0, **right([len(r["steps"]) for r in runs])),
        dict(
            name="least expected move",
            replays=0,
            **right([1 + min(range(len(r["own"])), key=lambda i: r["own"][i]) for r in runs]),
        ),
        dict(name="first change to the system", replays=0, **right(first_change)),
        dict(name="always step 2", replays=0, **right([2] * len(runs))),
        dict(name="random step", replays=0, **right([rng.randint(1, len(r["steps"])) for r in runs])),
    ]
    gap = [len(r["steps"]) - a for r, a in zip(runs, answer, strict=True) if a]
    out["again"] = simulate(runs, answer, n)
    out["cliff"] = cliff(runs, answer, n)
    out["brute"] = n * sum(len(r["steps"]) for r in runs) / len(runs)
    out["distance"] = dict(mean=sum(gap) / len(gap))
    return out


def average(values: list[float]) -> dict:
    """The mean of several trainings, and the range that holds the true mean with 95% certainty."""
    from scipy.stats import t

    half = t.ppf(0.975, len(values) - 1) * stdev(values) / sqrt(len(values)) if len(values) > 1 else 0.0
    return dict(mean=fmean(values), low=fmean(values) - half, high=fmean(values) + half)


def learn_summary() -> dict:
    """Training number 5 of every rule has the same lost runs and the same test incidents, so rules are compared in pairs."""
    groups = defaultdict(dict)
    for r in json.loads((RAW / "learn.json").read_text()):
        groups[r["rule"], r["size"], r["weight"]][r["seed"]] = r
    untrained, first, rows = groups.pop(("before", 0, 0.0)), groups["wrong turn", 100, 1.0], []
    before = average([x["tonight"] for x in untrained.values()])
    for (rule, size, weight), g in groups.items():
        rows.append(dict(
            rule=rule, runs=size, won_runs=weight > 0,
            **average([x["tonight"] for x in g.values()]),
            each=sorted(x["tonight"] for x in g.values()),
            behind=average([first[s]["tonight"] - x["tonight"] for s, x in g.items()]),
            **{k: fmean(x[k] for x in g.values()) for k in ("tonight_greedy", "textbook", "lessons", "replays")},
        ))  # fmt: skip
    tune = defaultdict(list)
    for r in json.loads((RAW / "learn_tune.json").read_text()):
        tune[r["rule"], r["size"], r["weight"]].append(r["tonight"])
    return dict(
        before=dict(before, **{k: fmean(x[k] for x in untrained.values()) for k in ("tonight_greedy", "textbook")}),
        runs=100,
        seeds=len(first),
        rows=sorted(rows, key=lambda r: -r["mean"]),
        tuning=[dict(rule=k[0], size=k[1], weight=k[2], mean=fmean(v), worst=min(v)) for k, v in sorted(tune.items())],
        why=json.loads((RAW / "learn_why.json").read_text()),
    )


def think_again(found: dict) -> Report:
    """What the search would believe after exactly the same replays if it had started without an opinion."""
    search = Search(len(found["wins"]) - 1, NEUTRAL, AFTER)
    for step, (wins, losses) in enumerate(zip(found["wins"], found["losses"], strict=True)):
        for win in [True] * wins + [False] * losses:
            search.record(step, win)
    return search.report()


def chat_summary() -> dict:
    """Experiment 3: what an ordinary language model solved, how it lost, and whether its wrong turns were found."""
    out = {}
    for name in ("commands", "runbook", "hint"):
        runs = json.loads((RAW / f"chat_{name}.json").read_text())["runs"]
        lost = [r for r in runs if r["outcome"] != "resolved"]
        calm = [r for r in lost if not r["broke"]]
        solved, unclear = len(runs) - len(lost), sum(any(c == "unclear" for c, _ in r["steps"]) for r in runs)
        out[name] = dict(
            runs=len(runs), solved=solved, interval=interval(solved, len(runs)), broke=len(lost) - len(calm),
            early=sum(r["outcome"] == "not resolved" for r in calm), late=sum(r["outcome"] == "out of time" for r in calm),
            unclear=unclear,
        )  # fmt: skip
        checked = [r for r in runs if "truth" in r]
        if checked:
            rows = []
            for r in checked:
                f, again = r["found"], think_again(r["found"])
                rows.append(dict(broke=r["broke"], truth=r["truth"], step=f["step"], sure=f["sure"], replays=f["replays"],
                                 won=sum(f["wins"]), neutral=dict(step=again.step, sure=again.sure)))  # fmt: skip
            out["search"] = dict(right=sum(r["truth"] == r["step"] for r in rows), runs=rows)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["fit"]:
        fit()
    else:
        out = {}
        if (RAW / "find_test.json").exists():
            out["find"] = find_summary()
        if (RAW / "learn.json").exists():
            out["learn"] = learn_summary()
        if (ROOT / "results" / "softer.json").exists():
            out["softer"] = json.loads((ROOT / "results" / "softer.json").read_text())
        if (RAW / "chat_hint.json").exists():
            out["chat"] = chat_summary()
        (ROOT / "results" / "summary.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1)[:6000])
