"""Training code. Needs PyTorch, so it is skipped where that is not installed."""

import copy

import pytest

torch = pytest.importorskip("torch")

from wrongturn.learn import Lesson, _score, encode, encode_runs, learn  # noqa: E402
from wrongturn.model import GPT, Config  # noqa: E402
from wrongturn.runtime import TinyModel  # noqa: E402
from wrongturn.tokenizer import OBS  # noqa: E402

LESSON = Lesson("02:14 cart err 31%", [("deploys cart", "v12 at 02:09")], "logs cart", "rollback cart")
WON = ("02:14 cart err 31%", [("logs cart", "tls cert expired"), ("renew cart", "done"), ("close", "resolved")])


def test_learning_prefers_the_better_move_and_folds_the_adapter_in():
    torch.manual_seed(0)
    tok = TinyModel.load().tok
    model = GPT(Config(vocab=len(tok.vocab), context=96, layers=2, heads=2, width=32))
    old, (ids, mask) = copy.deepcopy(model), encode(tok, [LESSON])
    gap = lambda m: float(torch.tensor([1.0, -1.0]) @ _score(m, ids, mask).detach())
    losses = learn(model, tok, [LESSON] * 8, steps=30, batch=8, lr=1e-2)
    assert losses[-1] < losses[0] == pytest.approx(0.693, abs=1e-3)
    assert gap(model) > gap(old) + 1
    assert all(m.lora_a is None for b in model.blocks for m in (b.q, b.down))


def test_rereading_a_won_run_makes_the_agents_own_words_more_likely():
    torch.manual_seed(0)
    tok = TinyModel.load().tok
    ids, mask = encode_runs(tok, [WON])
    own = [t for t, judged in zip(ids[0].tolist(), mask[0].tolist(), strict=True) if judged]
    words = [tok.encode(command) + [OBS] for command, _ in WON[1]]
    assert own == sum(words, [])  # what the tools answered is read, but never judged
    model = GPT(Config(vocab=len(tok.vocab), context=96, layers=2, heads=2, width=32))
    before = _score(model, ids, mask).item()
    learn(model, tok, [LESSON] * 8, [WON], steps=30, batch=8, lr=1e-2)
    assert _score(model, ids, mask).item() > before + 1


def test_nothing_to_learn_from_is_an_error():
    tok = TinyModel.load().tok
    with pytest.raises(ValueError, match="nothing to learn from"):
        learn(GPT(Config(vocab=len(tok.vocab), context=96, layers=2, heads=2, width=32)), tok, [])


def test_one_token_at_a_time_matches_reading_everything():
    torch.manual_seed(0)
    model = GPT(Config(vocab=50, context=32, layers=2, heads=2, width=32)).eval()
    for p in model.parameters():
        p.data += 0.05 * torch.randn_like(p)
    ids, cache = torch.randint(0, 50, (3, 12)), model.cache(3)
    for i in range(12):
        out = model.step(ids[:, i], torch.full((3,), i), cache)
    assert torch.allclose(out, model(ids)[:, -1], atol=1e-4)
