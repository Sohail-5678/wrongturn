"""The search on its own, with a made-up agent whose chances are known."""

import random

from wrongturn.search import AFTER, find_wrong_turn


def cliff(chances, seed):
    rng = random.Random(seed)
    return lambda ask: [rng.random() < chances[s - 1] for s in ask]


def many(luck: float, runs: int = 200, **how):
    """Runs with a clear edge, where a hopeless replay still wins with the chance `luck`."""
    right = sure = replays = 0
    for i in range(runs):
        edge = 1 + i % 8
        report = find_wrong_turn(8, cliff([0.6] * edge + [luck] * (8 - edge), i), seed=i, **how)
        right, sure, replays = right + (report.step == edge), sure + report.sure, replays + report.replays
    return right / runs, sure / runs, replays / runs


def test_finds_a_clear_cliff():
    right, _, replays = many(luck=0, after=AFTER)
    assert right >= 0.95
    assert replays < 40  # trying every step 5 times would already cost 40, and tell us less


def test_luck_does_not_fool_the_careful_default():
    right, sure, _ = many(luck=0.05)
    assert right >= 0.9
    assert sure - right < 0.05  # and it does not claim more than it knows
    assert many(luck=0.05, after=AFTER)[0] < 0.6  # why our own world's beliefs are not the default


def test_says_so_when_no_step_could_have_saved_the_run():
    found = [find_wrong_turn(6, cliff([0.0] * 6, i), seed=i, after=AFTER).step for i in range(20)]
    assert found.count(0) >= 18


def test_is_not_more_sure_than_it_should_be():
    said, right = 0.0, 0
    for i in range(300):
        rng = random.Random(i)
        edge = rng.randint(0, 8)
        chances = [rng.uniform(0.2, 0.9) for _ in range(edge)] + [0.0] * (8 - edge)
        report = find_wrong_turn(8, cliff(chances, i), seed=i, after=AFTER)
        said, right = said + report.sure, right + (report.step == edge)
    assert abs(said - right) / 300 < 0.08


def test_stays_within_its_budget():
    for budget in (4, 10, 33):
        assert find_wrong_turn(8, cliff([0.5] * 8, 1), budget=budget, sure=1.1).replays == budget
