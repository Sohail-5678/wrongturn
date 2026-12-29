"""Experiment 3: an ordinary language model takes the night shift. What does it solve, and how does it fail?

Any model behind an OpenAI-style address will do. The settings come from the environment, see .env.example.

  python experiments/any_model.py results/raw/chat_commands.json --no-runbook --no-hint --search 0
  python experiments/any_model.py results/raw/chat_runbook.json --no-hint
  python experiments/any_model.py results/raw/chat_hint.json --search 0

Every run goes into a log next to the result (.db). Stop the script and start it again, and it goes
on where it was.

Some of the runs in which the agent broke a healthy service are searched for their wrong turn. The
truth comes from a small brute force. No run can be won after the step that broke something, so it
starts there and goes back until other moves save at least 10% of the replays. If no step does, the
agent would have lost anyway, and the right answer is 0. The search is not told any of this.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from wrongturn.agents import COMMANDS, ONE_SERVICE, ChatAgent  # noqa: E402
from wrongturn.debugger import Debugger  # noqa: E402
from wrongturn.store import Store  # noqa: E402
from wrongturn.world import ROOT_LOGS, Run, make_incident  # noqa: E402


def look(seed: int, steps: list) -> dict:
    """What happened in a run, read from its commands: how it ended, and what the agent did on the way."""
    run, broke, knew = Run(make_incident(seed)), 0, False
    for i, (command, _) in enumerate(steps, 1):
        reply = run.act(command)
        broke = broke or (i if run.harmed else 0)
        knew = knew or (command == f"logs {run.inc.root}" and reply in ROOT_LOGS[run.inc.fault])
    last = [c for c, _ in steps[-3:]]
    return dict(seed=seed, steps=steps, outcome=run.outcome, broke=broke, knew=knew,
                stuck=run.outcome == "out of time" and len(set(last)) == 1)  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--incidents", type=int, default=60)
    p.add_argument("--first", type=int, default=60_000, help="first incident")
    p.add_argument("--no-runbook", action="store_true", help="tell it the commands, but not what usually helps")
    p.add_argument("--no-hint", action="store_true", help="do not explain that a command takes exactly one service")
    p.add_argument("--search", type=int, default=8, help="how many runs with a broken service to search")
    p.add_argument("--budget", type=int, default=64)
    p.add_argument("--check", type=int, default=20, help="replays per step for the brute force")
    p.add_argument("--parallel", type=int, default=4)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    agent, start = ChatAgent(calls=10**6), time.time()
    if a.no_runbook:
        agent.guide = COMMANDS
    if a.no_hint:
        agent.guide = agent.guide.replace(ONE_SERVICE, "")
    store = Store(a.out.with_suffix(".db"))
    debug = Debugger(agent, store, seed=0, parallel=a.parallel)
    say = lambda text: print(f"{time.time() - start:.0f}s  {text}", flush=True)  # noqa: E731

    def play(run: Run) -> list:
        steps: list = []
        debug._finish(run, steps)
        return steps

    seeds = range(a.first, a.first + a.incidents)
    names = {r["seed"]: r["id"] for r in store.runs(10**6) if r["outcome"]}
    todo = [s for s in seeds if s not in names]
    for i in range(0, len(todo), a.parallel):
        runs = [Run(make_incident(s)) for s in todo[i : i + a.parallel]]
        with ThreadPoolExecutor(a.parallel) as pool:  # play first, write to the log afterwards, in order
            played = list(pool.map(play, runs))
        for run, steps in zip(runs, played, strict=True):
            names[run.inc.seed] = name = store.open(run.inc.seed, run.inc.world, agent.name)
            for command, reply in steps:
                store.add(name, "step", dict(command=command, reply=reply))
            store.add(name, "end", dict(outcome=run.outcome))
        say(f"{len(names)} played, solved {sum(r['outcome'] == 'resolved' for r in store.runs(10**6))}")

    rows = [look(s, store.steps(names[s])) for s in seeds]
    if a.out.exists():  # searches that are done already, but only for exactly the same runs
        old = {json.dumps(r["steps"]): r for r in json.loads(a.out.read_text())["runs"]}
        for r in rows:
            r |= {k: v for k, v in old.get(json.dumps(r["steps"]), {}).items() if k in ("found", "truth", "saved")}

    def save() -> None:
        about = dict(model=agent.name, runbook=not a.no_runbook, hint=not a.no_hint)
        a.out.write_text(json.dumps(about | dict(runs=rows)))

    save()
    lost = [r for r in rows if r["outcome"] != "resolved"]
    say(f"solved {len(rows) - len(lost)} of {len(rows)}")
    for name, test in {
        "broke a healthy service": lambda r: r["broke"],
        "gave up or closed too early": lambda r: not r["broke"] and r["outcome"] == "not resolved",
        "ran out of time": lambda r: not r["broke"] and r["outcome"] == "out of time",
        "  of these, repeating one command": lambda r: not r["broke"] and r["stuck"],
        "wrote something that is not a command": lambda r: any(c == "unclear" for c, _ in r["steps"]),
        "had read the log that names the cause": lambda r: r["knew"],
    }.items():
        say(f"  {name}: {sum(bool(test(r)) for r in lost)} of {len(lost)} lost runs")

    broken = [r for r in rows if r["broke"]][: a.search]
    for r in broken:
        if "found" not in r:
            report, moves = debug.find(names[r["seed"]], a.budget)
            r["found"] = dict(step=report.step, sure=report.sure, replays=report.replays, wins=report.wins,
                              losses=report.losses, moves=moves)  # fmt: skip
            save()
        if "truth" not in r:
            replay_from, _ = debug.replays(names[r["seed"]])
            r["truth"], saved = 0, {}
            for step in range(r["broke"], 0, -1):
                saved[step] = sum(replay_from([step] * a.check)) / a.check
                if saved[step] >= 0.1:
                    r["truth"] = step
                    break
            r["saved"] = saved
            save()
        say(f"broke it at step {r['broke']}, brute force says {r['truth']}, "
            f"search says {r['found']['step']} ({r['found']['sure']:.0%}, {r['found']['replays']} replays)")  # fmt: skip
    if broken:
        say(f"right in {sum(r['truth'] == r['found']['step'] for r in broken)} of {len(broken)}")


if __name__ == "__main__":
    main()
