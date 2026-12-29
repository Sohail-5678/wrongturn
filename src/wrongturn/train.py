"""Train the model from nothing on textbook incidents. Runs on a CPU in under an hour, or on a free GPU.

python -m wrongturn.train --out model.pt --minutes 30
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .expert import demonstrate
from .model import GPT, Config
from .tokenizer import PAD, Tokenizer
from .transcript import longest_run, with_weights
from .world import make_incident

TRAIN_SEEDS = 1_000_000  # training incidents use seeds from here up, tests use seeds below


def examples(count: int, first: int = TRAIN_SEEDS):
    """Textbook incidents where the expert found and fixed the cause, slips and all.

    One seed in six is an aftermath: a run from the messy world where undoing a fresh release
    did not help. Everything up to that point has no weight in the loss. So the model learns how
    to carry on after such a mistake, but nobody ever shows it that it was one. Without these
    runs it was lost for words and undid the same release again and again.
    """
    out, seed = [], first
    while len(out) < count:
        aftermath = seed % 6 == 0
        inc = make_incident(seed, "tonight" if aftermath else "textbook")
        run, steps, slips = demonstrate(inc, seed, sloppy=0 if aftermath else 9)
        seed += 1
        if aftermath:
            undone, fresh = {f"rollback {n}" for n in inc.decoys}, {f"deploys {n}" for n in inc.decoys}
            first = next((i for i, (c, _) in enumerate(steps) if c in undone), None)
            if first is None:
                continue
            # what to do about the next fresh release is left open too, or it would learn to be careful
            slips = [i <= first or c in undone or steps[i - 1][0] in fresh for i, (c, _) in enumerate(steps)]
        if run.success or (run.fixed and run.outcome == "not resolved"):
            out.append((inc.alert, steps, slips))
    return out


def pack(tok: Tokenizer, runs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = [with_weights(tok, *r) for r in runs]
    longest = max(len(ids) for ids, _ in rows)
    ids = np.full((len(rows), longest), PAD, np.int64)
    weight = np.zeros((len(rows), longest), np.float32)
    for i, (t, w) in enumerate(rows):
        ids[i, : len(t)], weight[i, : len(t)] = t, w
    return ids, weight, np.array([len(t) for t, _ in rows])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="model.pt")
    p.add_argument("--vocab-out", default="vocab.json")
    p.add_argument("--runs", type=int, default=200_000)
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log", default="")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = examples(a.runs)
    tok = Tokenizer.train([x for alert, steps, _ in runs[:8000] for x in (alert, *(t for s in steps for t in s))], 512)
    with open(a.vocab_out, "w") as f:
        json.dump(tok.to_json(), f)
    ids, weight, length = pack(tok, runs)
    context = (max(ids.shape[1], longest_run(tok)) + 15) // 16 * 16
    model = GPT(Config(vocab=len(tok), context=context, width=a.width, layers=a.layers)).to(device)
    print(f"{model.size():,} weights | {length.sum():,} tokens | context {context} | {device}", flush=True)

    half = device == "cpu" or torch.cuda.is_bf16_supported(including_emulation=False)  # older free GPUs are not
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = np.random.default_rng(a.seed)
    start, budget, step, log = time.time(), a.minutes * 60, 0, []
    while True:
        done = (time.time() - start) / budget
        if done >= 1:
            break
        lr = a.lr * min(1, (step + 1) / 200) * (0.5 * (1 + math.cos(math.pi * done)) * 0.95 + 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        # runs of similar length together, so little time is spent on padding
        pool = rng.integers(0, len(ids), a.batch * 8)
        pool = pool[np.argsort(length[pool])]
        for chunk in rng.permutation(8):
            pick = pool[chunk * a.batch : (chunk + 1) * a.batch]
            n = length[pick].max()
            x = torch.from_numpy(ids[pick, :n]).to(device)
            w = torch.from_numpy(weight[pick, 1:n]).to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=half):
                logits = model(x[:, :-1])
            each = F.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten(), reduction="none")
            loss = (each * w.flatten()).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                own = (w == 1).flatten()
                log.append(dict(step=step, seconds=round(time.time() - start), loss=round(loss.item(), 4),
                                action_loss=round(each[own].mean().item(), 4)))  # fmt: skip
                if step % 200 == 0:
                    print(json.dumps(log[-1]), flush=True)
                    model.save(a.out)
    model.save(a.out)
    if a.log:
        with open(a.log, "w") as f:
            json.dump(dict(weights=model.size(), tokens_per_step=int(length.mean() * a.batch), log=log), f)
    print(f"done: {step} steps", flush=True)


if __name__ == "__main__":
    main()
