"""Write the answers that the TypeScript code must reproduce. Run after changing the model:  python tests/golden.py"""

import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from wrongturn.export import unpack
from wrongturn.learn import Lesson, _score, add_lora, encode, encode_runs
from wrongturn.moves import move_scores, possible_moves
from wrongturn.search import Search
from wrongturn.transcript import prompt
from wrongturn.world import SERVICES, VERBS, Run, make_incident

rng = random.Random(0)
model, tok = unpack(Path(__file__).parents[1] / "src" / "wrongturn" / "data")


def wander(seed, world):
    """Random commands, sensible or not, until the run ends."""
    inc, steps = make_incident(seed, world), []
    run, names = Run(inc), list(inc.services)
    while run.outcome is None:
        verb = rng.choice(VERBS[:-2] if rng.random() < 0.93 else [*VERBS, "dance"])
        guilty = rng.random() < 0.15
        name = inc.root if guilty else rng.choice(names if rng.random() < 0.95 else SERVICES)
        command = "close" if verb == "close" else f"{verb} {name}"
        steps.append((command, run.act(command)))
    return dict(
        seed=seed, world=world, alert=inc.alert, decoys=inc.decoys, safe=inc.safe, steps=steps, outcome=run.outcome
    )


runs = [wander(s, w) for s in range(150) for w in ("textbook", "tonight")]

long = [i for i, r in enumerate(runs) if len(r["steps"]) > 3]
scores = []
for i in long[:6]:
    r = runs[i]
    before = r["steps"][:3]
    ids = prompt(tok, r["alert"], before)
    with torch.no_grad():
        logits = model(torch.tensor([ids]))[0, -1]
    moves = possible_moves(r["alert"], before)
    p = move_scores(model, tok, r["alert"], before, moves).exp()
    scores.append(dict(run=i, ids=ids, logits=[round(x, 5) for x in logits.tolist()], moves=moves, chances=p.tolist()))

lessons = []
for i in long[6:9]:
    alert, steps = runs[i]["alert"], runs[i]["steps"]
    lessons.append(Lesson(alert, steps[:2], "logs " + steps[2][0].split()[-1], "check " + steps[3][0].split()[-1]))
won = [(runs[i]["alert"], runs[i]["steps"]) for i in long[9:11]]
params = add_lora(model, 4, 1)
gap = lambda: (lambda s: s[0::2] - s[1::2])(_score(model, *encode(tok, lessons)))  # noqa: E731
with torch.no_grad():
    before = gap()  # a new adapter changes nothing, so this is the original model
    for q in params:  # give B some weight so that every gradient path is exercised
        if q.abs().sum() == 0:
            q += 0.02 * torch.randn_like(q)
loss = -torch.nn.functional.logsigmoid(0.3 * (gap() - before)).mean()
ids, mask = encode_runs(tok, won)
(loss - (_score(model, ids, mask) / mask.sum(1)).mean()).backward()
# the browser stores A and B input-first, which is the transpose of PyTorch's layout
flat = lambda f: [x for q in params for x in f(q).T.flatten().tolist()]  # noqa: E731
lora = dict(
    lessons=[vars(x) for x in lessons], won=[dict(alert=a, steps=s) for a, s in won], before=before.tolist(), loss=loss.item(),
    weights=[round(x, 7) for x in flat(lambda q: q.data)], gradient=[float(f"{x:.6g}") for x in flat(lambda q: q.grad)],
)  # fmt: skip

search, tests = Search(8), []
for _ in range(40):
    step = search.next()
    win = rng.random() < (0.6 if step <= 5 else 0.03)
    search.record(step, win)
    tests.append(dict(step=step, win=win, belief=search.belief()))

out = Path(__file__).parents[1] / "web" / "test" / "golden.json"
out.write_text(json.dumps(dict(runs=runs, scores=scores, lora=lora, search=tests)))
print(f"{out.stat().st_size / 1e6:.1f} MB of answers")
