"""NumPy, PyTorch and the browser must agree. The expected answers were written by PyTorch."""

import json
from pathlib import Path

import numpy as np
import pytest

from wrongturn.runtime import DATA, TinyModel, softmax
from wrongturn.transcript import longest_run, prompt
from wrongturn.world import CHANGE, LOOK, Run, make_incident

ROOT = Path(__file__).parents[1]
GOLDEN = json.loads((ROOT / "web" / "test" / "golden.json").read_text())


@pytest.fixture(scope="module")
def model():
    return TinyModel.load()


def test_page_and_package_ship_the_same_model():
    for name in ("model.bin", "model.json"):
        assert (DATA / name).read_bytes() == (ROOT / "web" / "public" / name).read_bytes()


def test_same_scores_and_chances_as_pytorch(model):
    for want in GOLDEN["scores"]:
        run = GOLDEN["runs"][want["run"]]
        ids, memory = prompt(model.tok, run["alert"], run["steps"][:3]), model.memory()
        assert ids == want["ids"]
        scores = model.feed(memory, ids)
        assert np.abs(scores - want["logits"]).max() < 2e-3
        assert model.chances(memory, scores, want["moves"]) == pytest.approx(want["chances"], abs=1e-3)


def test_rewinding_is_only_forgetting(model):
    ids, memory = GOLDEN["scores"][0]["ids"], model.memory()
    model.feed(memory, ids[:5])
    model.feed(memory, ids[9:14])  # go one way,
    memory.length = 5  # step back,
    again = model.feed(memory, ids[5:])  # and go the other way
    assert np.allclose(again, model.feed(model.memory(), ids), atol=1e-4)


def test_the_longest_possible_run_fits_in_the_models_memory(model):
    """The limit once came from the longest training example. After half a million replays, one was longer."""
    size = lambda *texts: sum(len(model.tok.encode(t)) for t in texts)  # noqa: E731
    for seed in range(60):
        inc = make_incident(seed)
        for command in (f"{verb} {name}" for verb in LOOK + CHANGE for name in inc.services):
            assert size(command, Run(inc).act(command)) <= size("check inventory", "err 48% cpu 99% mem 99%")
    assert longest_run(model.tok) <= model.config["context"]


def test_text_survives_the_tokenizer(model):
    for run in GOLDEN["runs"][:60]:
        for text in [run["alert"], *(t for s in run["steps"] for t in s)]:
            assert model.tok.decode(model.tok.encode(text)) == text


def test_softmax_handles_large_scores():
    assert softmax(np.array([1000.0, 0.0])).tolist() == [1.0, 0.0]
