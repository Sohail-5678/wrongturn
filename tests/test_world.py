"""The simulated world must be exactly repeatable, or rewinding a run would mean nothing."""

import json
from pathlib import Path

import pytest

from wrongturn.expert import demonstrate
from wrongturn.world import FIX, MAX_STEPS, Run, make_incident, replay


def cure(inc):
    return f"{FIX[inc.fault]} {inc.root}"


def test_same_seed_same_incident():
    assert make_incident(7) == make_incident(7)
    assert make_incident(7).alert != make_incident(8).alert


def test_replaying_the_commands_rebuilds_the_run():
    for seed in range(200):
        inc = make_incident(seed)
        run, steps, _ = demonstrate(inc, seed, sloppy=20)
        again = Run(inc)
        assert [again.act(c) for c, _ in steps] == [r for _, r in steps]
        assert (again.outcome, again.harmed, again.fixed) == (run.outcome, run.harmed, run.fixed)


def test_both_twins_give_the_same_300_recorded_runs():
    """The browser has the same test on the same file, web/test/parity.test.ts."""
    golden = json.loads((Path(__file__).parents[1] / "web" / "test" / "golden.json").read_text())
    for old in golden["runs"]:
        inc = make_incident(old["seed"], old["world"])
        run = Run(inc)
        assert (inc.alert, inc.decoys, inc.safe) == (old["alert"], old["decoys"], old["safe"])
        assert [[c, run.act(c)] for c, _ in old["steps"]] == old["steps"]
        assert run.outcome == old["outcome"]


def test_fixing_the_cause_and_closing_resolves_it():
    for seed in range(200):
        inc = make_incident(seed)
        commands = [cure(inc)] if inc.fault == "outside" else [cure(inc), "close"]
        assert replay(inc, commands).success


def leak(harmless: bool):
    """An incident whose cause is a memory leak, away from the service that raised the alert."""
    good = lambda i: i.fault == "leak" and len(i.path) > 1 and (i.entry in i.safe) == harmless  # noqa: E731
    return next(i for i in map(make_incident, range(1000)) if good(i))


def test_undoing_a_healthy_release_cannot_be_repaired():
    inc = leak(harmless=False)
    run = replay(inc, [f"rollback {inc.entry}", cure(inc)])
    assert run.fixed and run.err(inc.entry) == 14
    assert run.act("close") == f"not resolved, {inc.entry} err 14%"
    assert not run.success


def test_some_releases_can_be_undone_without_damage():
    inc = leak(harmless=True)
    assert replay(inc, [f"rollback {inc.entry}", cure(inc), "close"]).success


def test_a_run_ends_after_ten_steps():
    inc = make_incident(1)
    run = replay(inc, [f"check {inc.entry}"] * MAX_STEPS)
    assert run.outcome == "out of time"
    with pytest.raises(RuntimeError):
        run.act("close")


def test_nonsense_is_answered_not_executed():
    inc = make_incident(1)
    run = Run(inc)
    assert run.act("rm -rf /") == "unknown command"
    assert run.act(f"close {inc.entry}") == "unknown command" and run.outcome is None
    assert run.act("logs nowhere") == "no such service"
    assert not run.fixed and not run.harmed
