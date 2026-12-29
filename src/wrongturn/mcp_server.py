"""The debugger as an MCP server, so that your editor or any other MCP client can use it.

  wrongturn mcp

Every tool works on the simulated world only. Arguments are checked before anything runs.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from threading import Lock

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .agents import COMMAND, TinyAgent
from .debugger import Debugger
from .store import HOME, Store
from .world import make_incident


def build(path: str | Path = HOME) -> MCPServer:
    server = MCPServer(
        "wrongturn",
        instructions="A small agent handles simulated on-call incidents. Play one, read the run, find the step that lost it, and test your own idea with what_if.",
    )
    debug, lock = Debugger(TinyAgent(), Store(path)), Lock()

    @contextmanager
    def turn():
        """One tool at a time. A mistake in the arguments is explained to the caller, not hidden as a crash."""
        with lock:
            try:
                yield
            except (KeyError, ValueError) as e:
                raise ToolError(e.args[0]) from None

    def describe(name: str) -> dict:
        info, end = debug.store.run(name), [e for e in debug.store.events(name) if e["kind"] == "end"]
        steps = [dict(step=i, command=c, reply=r) for i, (c, r) in enumerate(debug.store.steps(name), 1)]
        return dict(
            run=name, alert=make_incident(info["seed"], info["world"]).alert, steps=steps,
            outcome=end[-1]["outcome"] if end else None, parent=info["parent"],
        )  # fmt: skip

    @server.tool()
    def play_incident(seed: int, world: str = "tonight") -> dict:
        """Let the agent handle one incident. The same seed always gives the same incident. world: tonight or textbook."""
        if world not in ("tonight", "textbook"):
            raise ToolError("world must be tonight or textbook")
        with turn():
            return describe(debug.play(seed, world))

    @server.tool()
    def list_runs(limit: int = 20) -> list[dict]:
        """The most recent runs, newest first."""
        with turn():
            return debug.store.runs(max(1, min(limit, 100)))

    @server.tool()
    def show_run(run: str) -> dict:
        """Everything that happened in one run."""
        with turn():
            return describe(run)

    @server.tool()
    def what_if(run: str, step: int, command: str) -> dict:
        """Go back to a step, run another command there, and let the agent finish on its own. The old run is kept."""
        if not COMMAND.match(command):
            raise ToolError("a command is a verb and a service, for example: logs checkout. Or just: close")
        with turn():
            return describe(debug.what_if(run, step, command))

    @server.tool()
    def find_wrong_turn(run: str, budget: int = 64) -> dict:
        """Find the step that lost a failed run, by replaying it from different steps."""
        with turn():
            report, moves = debug.find(run, max(4, min(budget, 256)))
        return dict(
            step=report.step or None, sure=round(report.sure, 3), replays=report.replays,
            other_moves={m: dict(saved=w, tried=t) for m, (w, t) in moves.items()},
        )  # fmt: skip

    return server


def serve(path: str | Path = HOME) -> None:
    build(path).run()  # talks over standard input and output
