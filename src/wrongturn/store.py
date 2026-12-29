"""Every run is a list of events that is only ever added to.

Nothing about a run is stored anywhere else. Its state at any step is worked out by reading its
events again from the start, which is what makes it possible to pause a run, continue it later,
or go back to step 4 and try something else. A branch does not copy its parent. It points at it.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path

SCHEMA = """
create table if not exists runs (
  id text primary key, seed integer not null, world text not null, agent text not null,
  parent text references runs(id), kept integer not null default 0,
  started text not null default (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
create table if not exists events (
  run text not null references runs(id), n integer not null, kind text not null, body text not null,
  at text not null default (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
  primary key (run, n)
);
create trigger if not exists events_are_final before update on events
  begin select raise(abort, 'events cannot be changed'); end;
create trigger if not exists events_stay before delete on events
  begin select raise(abort, 'events cannot be deleted'); end;
create trigger if not exists events_are_new before insert on events
  when exists (select 1 from events where run = new.run and n = new.n)
  begin select raise(abort, 'events cannot be replaced'); end;
create trigger if not exists runs_are_final before update on runs
  begin select raise(abort, 'runs cannot be changed'); end;
create trigger if not exists runs_stay before delete on runs
  begin select raise(abort, 'runs cannot be deleted'); end;
create trigger if not exists runs_are_new before insert on runs
  when exists (select 1 from runs where id = new.id)
  begin select raise(abort, 'runs cannot be replaced'); end;
"""


HOME = Path.home() / ".wrongturn" / "runs.db"  # the same runs from every folder, on the command line and over MCP


class Store:
    def __init__(self, path: str | Path = HOME):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Any thread may use it, one at a time. The MCP server runs its tools on worker threads.
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("pragma foreign_keys = on;" + SCHEMA)

    def open(self, seed: int, world: str, agent: str, parent: str | None = None, kept: int = 0) -> str:
        run = uuid.uuid4().hex[:8]
        with self.db:
            self.db.execute(
                "insert into runs (id, seed, world, agent, parent, kept) values (?, ?, ?, ?, ?, ?)",
                (run, seed, world, agent, parent, kept),
            )
        return run

    def add(self, run: str, kind: str, body: dict) -> None:
        with self.db:
            self.db.execute(
                "insert into events (run, n, kind, body) select ?, coalesce(max(n), 0) + 1, ?, ? from events where run = ?",
                (run, kind, json.dumps(body), run),
            )

    def run(self, run: str) -> dict:
        row = self.db.execute("select * from runs where id = ?", (run,)).fetchone()
        if row is None:
            raise KeyError(f"there is no run called {run}")
        return dict(row)

    def events(self, run: str) -> list[dict]:
        rows = self.db.execute("select n, kind, body, at from events where run = ? order by n", (run,))
        return [dict(n=r["n"], kind=r["kind"], at=r["at"], **json.loads(r["body"])) for r in rows]

    def steps(self, run: str) -> list[tuple[str, str]]:
        """All steps of a run. A branch starts with the steps it kept from its parent."""
        info = self.run(run)
        head = self.steps(info["parent"])[: info["kept"]] if info["parent"] else []
        return head + [(e["command"], e["reply"]) for e in self.events(run) if e["kind"] == "step"]

    def runs(self, limit: int = 20) -> list[dict]:
        rows = self.db.execute(
            """select r.*, (select json_extract(body, '$.outcome') from events e
                            where e.run = r.id and e.kind = 'end' order by n desc limit 1) as outcome
               from runs r order by r.started desc, r.rowid desc limit ?""",
            (limit,),
        )
        return [dict(r) for r in rows]
