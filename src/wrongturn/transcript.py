"""How a run is written down as tokens.

  <alert> 02:14 checkout err 31% <act> logs checkout <obs> timeout calling cart <act> ... <end>

The model writes what comes after <act>. When it writes <obs> it is asking for the tool's
reply, so generation stops there and the runtime fills the reply in.
"""

from __future__ import annotations

from .tokenizer import ACT, ALERT, END, OBS, Tokenizer
from .world import MAX_STEPS

MAX_COMMAND = 6  # tokens. A real command needs two.


def prompt(tok: Tokenizer, alert: str, steps, ending: bool = False) -> list[int]:
    ids = [ALERT, *tok.encode(alert)]
    for command, reply in steps:
        ids += [ACT, *tok.encode(command), OBS, *tok.encode(reply)]
    return ids + [END if ending else ACT]


def longest_run(tok: Tokenizer) -> int:
    """The most tokens the model may ever have to read. `check` has the longest reply, so: check, check, check, ..."""
    step = ("check inventory", "err 48% cpu 99% mem 99%")
    return len(prompt(tok, "02:14 inventory err 48%", [step] * (MAX_STEPS - 1))) + MAX_COMMAND


def with_weights(tok: Tokenizer, alert: str, steps, slips, background: float = 0.1):
    """Tokens plus how much each one counts in the loss.

    The agent's own words count fully, tool replies a little, and the expert's slips not at all.
    """
    ids = [ALERT, *tok.encode(alert)]
    weight = [background] * len(ids)
    for (command, reply), slip in zip(steps, slips, strict=True):
        c, r = tok.encode(command), tok.encode(reply)
        ids += [ACT, *c, OBS, *r]
        weight += [background] + [0.0 if slip else 1.0] * (len(c) + 1) + [background] * len(r)
    return ids + [END], weight + [background]
