"""The log, the rewinding, the MCP server and the chat adapter."""

import asyncio
import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from wrongturn.agents import ChatAgent, TinyAgent
from wrongturn.cli import main
from wrongturn.debugger import Debugger
from wrongturn.store import Store
from wrongturn.world import make_incident


class Scripted:
    """An agent with one bad habit: it undoes the first release it hears about, then does everything right."""

    name = "scripted"

    def next(self, alert, steps):
        inc = self.inc
        if not steps:
            return f"deploys {inc.entry}"
        if len(steps) == 1:
            return f"rollback {inc.entry}"
        return f"restart {inc.root}" if len(steps) == 2 else "close"

    def others(self, alert, steps, taken):
        return [(f"logs {self.inc.entry}", 1.0)]


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "runs.db")


@pytest.fixture
def lost(store):
    agent = Scripted()
    bad = lambda i: i.fault == "leak" and len(i.path) > 1 and i.entry not in i.safe  # noqa: E731
    agent.inc = next(i for i in map(make_incident, range(1000)) if bad(i))
    debug = Debugger(agent, store, seed=1)
    return debug, debug.play(agent.inc.seed)


def test_the_log_can_only_grow(store, lost):
    _, run = lost
    for sql in (
        "update events set body = '{}'",
        "delete from events",
        "insert or replace into events (run, n, kind, body) select run, n, kind, '{}' from events",
        "update runs set seed = 1",
        "delete from runs",
        "insert or replace into runs (id, seed, world, agent) select id, 1, world, agent from runs",
    ):
        with pytest.raises(sqlite3.IntegrityError):
            store.db.execute(sql)
    assert [e["kind"] for e in store.events(run)] == ["alert", "step", "step", "step", "step", "end"]


def test_finds_the_step_that_did_the_damage(store, lost):
    debug, run = lost
    assert store.events(run)[-1]["outcome"] == "not resolved"
    report, moves = debug.find(run)
    assert report.step == 2 and report.sure > 0.9
    assert moves == {f"logs {debug.agent.inc.entry}": [report.wins[2]] * 2}


def test_what_if_keeps_the_past_and_changes_the_future(store, lost):
    debug, run = lost
    branch = debug.what_if(run, 2, f"logs {debug.agent.inc.entry}")
    assert store.steps(branch)[0] == store.steps(run)[0]
    assert store.steps(branch)[1] != store.steps(run)[1]
    assert store.events(branch)[-1]["outcome"] == "resolved"
    assert len(store.steps(run)) == 4  # the old run is untouched
    with pytest.raises(ValueError):
        debug.what_if(run, 9, "close")


def test_a_run_is_only_replayed_by_the_agent_that_played_it(store, lost):
    _, run = lost
    other = Debugger(TinyAgent(), store)
    for ask in (lambda: other.find(run), lambda: other.what_if(run, 1, "close")):
        with pytest.raises(ValueError, match="played by scripted"):
            ask()
    with pytest.raises(ValueError, match="no steps"):
        other.find(store.open(1, "tonight", "tiny"))


def test_the_built_in_model_plays_and_is_searched(store):
    debug = Debugger(TinyAgent(seed=3), store, seed=3)
    runs = [debug.play(s) for s in range(12)]
    ends = {r: store.events(r)[-1]["outcome"] for r in runs}
    assert "resolved" in ends.values()
    failed = next(r for r, e in ends.items() if e != "resolved")
    report, _ = debug.find(failed, budget=16)
    assert 0 <= report.step <= len(store.steps(failed)) and report.replays <= 16
    solved = next(r for r, e in ends.items() if e == "resolved")
    with pytest.raises(ValueError):
        debug.find(solved)


def test_command_line(tmp_path, capsys):
    db = ["--db", str(tmp_path / "cli.db")]
    assert main([*db, "play", "5"]) == 0
    name = capsys.readouterr().out.split("(run ")[1].split(")")[0]
    assert main([*db, "show", name]) == 0 and main([*db, "runs"]) == 0
    assert name in capsys.readouterr().out
    assert main([*db, "show", "nope"]) == 1
    Store(db[1]).open(5, "tonight", "some-model")
    assert main([*db, "find", Store(db[1]).runs()[0]["id"]]) == 1
    assert "--agent chat" in capsys.readouterr().err


def test_mcp_server(tmp_path):
    pytest.importorskip("mcp")
    from wrongturn.mcp_server import build

    server = build(str(tmp_path / "mcp.db"))

    def call(tool, **args):
        return asyncio.run(server.call_tool(tool, args))

    tools = {t.name for t in asyncio.run(server.list_tools())}
    assert tools == {"play_incident", "list_runs", "show_run", "what_if", "find_wrong_turn"}
    text = json.dumps(call("play_incident", seed=5), default=lambda o: getattr(o, "__dict__", str(o)))
    assert make_incident(5).alert in text
    for args, answer in (
        (dict(run="x", step=1, command="logs checkout; rm -rf /"), "verb and a service"),
        (dict(run="x", step=1, command="logs checkout"), "no run called x"),
    ):
        with pytest.raises(Exception, match=answer):
            call("what_if", **args)


class Provider(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append((self.path, self.headers["Authorization"], body))
        if self.path.startswith("/moved"):
            self.send_response(302)
            self.send_header("Location", "/v1/chat/completions")
            return self.end_headers()
        busy = len(self.seen) == 1
        self.send_response(429 if busy else 200)
        if busy:
            self.send_header("Retry-After", "0")
        self.end_headers()
        self.wfile.write(
            b""
            if busy
            else json.dumps(
                {"choices": [{"message": {"content": "<think>rollback cart</think>\n`logs cart`"}}]}
            ).encode()
        )

    def log_message(self, *_):
        pass


def test_chat_models_are_retried_and_their_words_are_checked(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("WRONGTURN_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("WRONGTURN_MODEL", "some-model")
    monkeypatch.setenv("WRONGTURN_KEY", "not-a-real-key")
    agent = ChatAgent(calls=3)
    assert agent.next("02:14 cart err 31%", [("check cart", "err 31%")]) == "logs cart"
    path, key, body = Provider.seen[-1]
    assert path == "/v1/chat/completions" and key == "Bearer not-a-real-key"
    assert body["messages"][-1]["content"] == "reply: err 31%"
    agent.next("02:14 cart err 31%", [])
    with pytest.raises(SystemExit, match="limit"):
        agent.next("02:14 cart err 31%", [])

    monkeypatch.setenv("WRONGTURN_URL", f"http://127.0.0.1:{server.server_port}/moved")
    calls = len(Provider.seen)
    with pytest.raises(SystemExit, match="302"):  # it does not follow, so the key stays here
        ChatAgent().next("02:14 cart err 31%", [])
    assert len(Provider.seen) == calls + 1
    server.shutdown()
    server.server_close()
    with pytest.raises(SystemExit, match="No answer"):
        ChatAgent().next("02:14 cart err 31%", [])
    for url in ("http://example.com/v1", "http://localhost.example.com/v1", "http://localhost@example.com/v1"):
        monkeypatch.setenv("WRONGTURN_URL", url)
        with pytest.raises(SystemExit, match="https"):
            ChatAgent()


@pytest.mark.parametrize(
    "text, want",
    [
        ("rollback cart", "rollback cart"),
        ("> **Close**", "close"),
        ("rm -rf /", "unclear"),
        ("logs nowhere", "unclear"),
        ("", "unclear"),
    ],
)
def test_only_real_commands_get_through(text, want):
    assert ChatAgent.read(text) == want
