"""Command line:  wrongturn play | find | what-if | show | runs | mcp"""

from __future__ import annotations

import argparse
import random
import sys

from .agents import ChatAgent, TinyAgent
from .debugger import Debugger
from .store import HOME, Store
from .world import make_incident

COLOUR = sys.stdout.isatty()


def paint(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if COLOUR else text


def show(store: Store, name: str, wrong: int = 0) -> None:
    info, steps = store.run(name), store.steps(name)
    print(make_incident(info["seed"], info["world"]).alert)
    for i, (command, reply) in enumerate(steps, 1):
        line = f"  {i:2}  {command:20} {reply}"
        print(paint(line, "31;1") if i == wrong else paint(line, "2") if wrong and i > wrong else line)
    end = [e for e in store.events(name) if e["kind"] == "end"]
    print(f"  {end[-1]['outcome'] if end else 'not finished'}   (run {name})")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="wrongturn", description="Find the step where an agent went wrong.")
    p.add_argument("--db", default=HOME, help="where runs are kept (default: %(default)s)")
    p.add_argument(
        "--agent", choices=("tiny", "chat"), default="tiny", help="the built-in model, or your own chat model"
    )
    p.add_argument("--calls", type=int, default=400, help="most requests to send to a chat model")
    p.add_argument("--parallel", type=int, default=1, help="chat model only: how many replays to run at once")
    do = p.add_subparsers(dest="do", required=True)
    a = do.add_parser("play", help="let the agent handle one incident")
    a.add_argument("seed", type=int, nargs="?", help="which incident (random if left out)")
    a.add_argument("--world", choices=("tonight", "textbook"), default="tonight")
    a.add_argument("--until-lost", action="store_true", help="keep playing until it loses one")
    a = do.add_parser("find", help="find the wrong turn of a lost run")
    a.add_argument("run")
    a.add_argument("--budget", type=int, default=64, help="most replays to use")
    a = do.add_parser("what-if", help="go back to a step and do something else")
    a.add_argument("run")
    a.add_argument("step", type=int)
    a.add_argument("command", help='for example "logs checkout"')
    a = do.add_parser("show", help="print one run")
    a.add_argument("run")
    do.add_parser("runs", help="list recent runs")
    do.add_parser("mcp", help="serve all of this to Claude, Cursor and other MCP clients")
    a = p.parse_args(argv)

    if a.do == "mcp":
        from .mcp_server import serve

        serve(a.db)
        return 0
    store = Store(a.db)
    try:
        if a.do == "runs":
            for r in store.runs():
                branch = f"from {r['parent']} after step {r['kept']}" if r["parent"] else ""
                print(
                    f"{r['id']}  {r['started'][:19]}  {r['agent']:10.10}  seed {r['seed']:<8} {r['outcome'] or 'not finished':13} {branch}"
                )
        elif a.do == "show":
            show(store, a.run)
        else:
            chat = a.agent == "chat"
            debug = Debugger(ChatAgent(a.calls) if chat else TinyAgent(), store, parallel=a.parallel if chat else 1)
            if a.do == "play":
                name = debug.play(random.randrange(10**6) if a.seed is None else a.seed, a.world)
                while a.until_lost and store.events(name)[-1]["outcome"] == "resolved":
                    name = debug.play(random.randrange(10**6), a.world)
                show(store, name)
            elif a.do == "what-if":
                show(store, debug.what_if(a.run, a.step, a.command))
            else:
                dots = lambda step, move, won: print(paint("●", "36") if won else paint("○", "31"), end="", flush=True)  # noqa: E731
                report, moves = debug.find(a.run, a.budget, on_replay=dots)
                print(f"\n{report.replays} replays")
                show(store, a.run, report.step)
                if not report.step:
                    print(f"\nNo single step could have saved this run ({report.sure:.0%} sure).")
                    return 0
                print(f"\nStep {report.step} lost the run ({report.sure:.0%} sure). Other moves there:")
                for move, (won, tries) in sorted(moves.items(), key=lambda x: -x[1][0] / x[1][1]):
                    print(f"  {move:20} saved {won} of {tries}")
    except (KeyError, ValueError) as e:
        hint = (
            " Use --agent chat and the same WRONGTURN_MODEL."
            if "cannot replay it" in str(e) and a.agent == "tiny"
            else ""
        )
        print(f"{e.args[0]}.{hint}" if hint else e.args[0], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
