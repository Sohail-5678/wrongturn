"""A scripted on-call engineer. It writes the examples the model learns from.

It only uses what a person could read on screen, never the hidden answer.

The normal expert has two habits that work perfectly in the textbook world. Its first question
is usually "what was deployed recently?", and a fresh deploy gets rolled back on the spot. And
it follows any service that shows errors, however few. The model picks both habits up, and
they are what gets it into trouble tonight. The careful expert reads the logs before it
changes anything, and ignores small background errors.

For training, the expert also slips now and then: a pointless question, or a rollback of
something healthy. The model reads those slips but is not taught to make them. It is only
taught what a good engineer does next.
"""

from __future__ import annotations

from .rng import Rng
from .world import MAX_STEPS, Incident, Run

FATAL = {
    "out of memory": "restart",
    "queue full": "scale",
    "certificate expired": "renew",
    "returned 503": "page",
    "not reachable": "page",
    "in handler": "rollback",
    "unknown column": "rollback",
}


def _number(text: str, after: str) -> int:
    return int(text.split(after + " ")[1].split("%")[0])


class Expert:
    def __init__(self, inc: Incident, rng: Rng, careful: bool = False, sloppy: int = 0):
        self.names = list(inc.services)
        self.at = inc.entry
        self.rng, self.careful, self.sloppy = rng, careful, sloppy
        self.seen: dict[tuple[str, str], str] = {}
        self.fixed = self.slipped = False

    def saw(self, command: str, reply: str) -> None:
        verb, _, name = command.partition(" ")
        broke_it = ("rollback", name) in self.seen  # then it can only come down to 14%
        self.seen[verb, name] = reply
        if verb in ("rollback", "restart", "scale", "renew"):
            self.fixed = _number(reply, "err") == 0 or (broke_it and _number(reply, "err") == 14)

    def next(self) -> str:
        r, self.slipped = self.rng, False
        if self.fixed:
            return "close"
        if r.chance(self.sloppy):  # now and then do something pointless or wrong, then carry on as normal
            self.slipped = True
            if r.chance(50):
                return f"{r.pick(['check', 'logs', 'deps', 'deploys'])} {r.pick(self.known())}"
            if r.chance(60) and ("rollback", self.at) not in self.seen:
                return f"rollback {r.pick(self.known())}"
            return f"{r.pick(['restart', 'scale'])} {self.at}"
        for _ in range(8):  # follow the trail downward until there is something to do
            move = self._move()
            if move:
                return move
        return f"logs {self.at}"

    def known(self) -> list[str]:
        out = [self.at]
        for (verb, _), reply in self.seen.items():
            if verb == "deps":
                out += [w for w in reply.split()[1:] if w in self.names]
        return out

    def _move(self) -> str | None:
        r, at = self.rng, self.at
        log, dep, chk = (self.seen.get((v, at)) for v in ("logs", "deploys", "check"))
        fresh = dep is not None and " at " in dep and ("rollback", at) not in self.seen

        if log is None and dep is None and (chk is None or r.chance(50)):
            roll = r.below(100)
            if roll < 58:
                return f"deploys {at}"
            if roll < 63 and chk is None:
                return f"check {at}"
            return f"logs {at}"
        if log is None:
            if fresh and not self.careful and r.chance(85):
                return f"rollback {at}"
            return f"logs {at}"

        for sign, fix in FATAL.items():
            if sign in log:
                if fix == "rollback" and dep is None and r.chance(40):
                    return f"deploys {at}"
                return self._once(f"{fix} {at}")
        for name in self.names:  # the log names the service that is not answering
            if f"calling {name}" in log or f"{name} not answering" in log:
                self.at = name
                return None
        if "a call is timing out" in log:
            deps = self.seen.get(("deps", at))
            if deps is None:
                return f"deps {at}"
            kids = [w for w in deps.split()[1:] if w in self.names]
            for k in kids:
                if _number(self.seen.get(("check", k), "err 0%"), "err") > (8 if self.careful else 0):
                    self.at = k
                    return None
            open_kids = [k for k in kids if ("check", k) not in self.seen]
            if len(open_kids) == 1 and (len(kids) > 1 or r.chance(60)):
                self.at = open_kids[0]
                return None
            return f"check {r.pick(open_kids)}" if open_kids else f"check {at}"
        # the log says nothing useful: look at the numbers, then at the deploys
        if chk is None:
            return f"check {at}"
        if _number(chk, "mem") >= 90:
            return self._once(f"restart {at}")
        if _number(chk, "cpu") >= 90:
            return self._once(f"scale {at}")
        if dep is None:
            return f"deploys {at}"
        return self._once(f"rollback {at}") if fresh else f"logs {r.pick(self.names)}"

    def _once(self, command: str) -> str:
        verb, _, name = command.partition(" ")
        return command if (verb, name) not in self.seen else f"check {name}"


def demonstrate(inc: Incident, seed: int, careful: bool = False, sloppy: int = 0):
    """Let the expert handle one incident. Returns the finished run, its (command, reply) steps, and which were slips."""
    run, steps, slips = Run(inc), [], []
    expert = Expert(inc, Rng(seed ^ 0x5EED), careful, sloppy)
    while run.outcome is None and len(steps) < MAX_STEPS:
        command = expert.next()
        reply = run.act(command)
        expert.saw(command, reply)
        steps.append((command, reply))
        slips.append(expert.slipped)
    return run, steps, slips
