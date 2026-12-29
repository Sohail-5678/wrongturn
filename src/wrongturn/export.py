"""Pack the trained model for the browser: one byte per weight, plus one scale per row.

  python -m wrongturn.export model.pt vocab.json

Writes the same two files for the web page and for the Python package. The experiments use them too.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from .model import GPT, PARTS, Config
from .tokenizer import Tokenizer


def matrices(model: GPT) -> list[np.ndarray]:
    """Every matrix with inputs as rows, in the order the browser reads them."""
    pad = -model.c.vocab % 4
    out = [model.embed.weight]
    out += [getattr(b, p).weight.T for b in model.blocks for p in PARTS]
    out += [torch.nn.functional.pad(model.head.weight.T, (0, pad))]
    return [m.detach().float().numpy() for m in out]


def squeeze(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = np.abs(m).max(1, keepdims=True) / 127
    scale[scale == 0] = 1
    return np.round(m / scale).astype(np.int8), scale[:, 0].astype(np.float32)


def rounded(model: GPT) -> GPT:
    """The same model after the trip through one byte per weight. What the browser really runs."""
    import copy

    m = copy.deepcopy(model)
    parts = [m.embed.weight] + [getattr(b, p).weight for b in m.blocks for p in PARTS] + [m.head.weight]
    for i, (p, big) in enumerate(zip(parts, matrices(model), strict=True)):
        byte, scale = squeeze(big)
        back = torch.from_numpy(byte * scale[:, None])
        if i == len(parts) - 1:
            back = back[:, : model.c.vocab]
        p.data = back if i == 0 else back.T.contiguous()
    return m


def unpack(folder: Path, name: str = "model") -> tuple[GPT, Tokenizer]:
    """The way back: the exact weights that the browser runs, as a PyTorch model."""
    about = json.loads((folder / f"{name}.json").read_text())
    model, blob, at = GPT(Config(**about["config"])).eval(), (folder / f"{name}.bin").read_bytes(), 0
    shapes = [m.shape for m in matrices(model)]
    scales = []
    for rows, _ in shapes:
        scales.append(np.frombuffer(blob, np.float32, rows, at))
        at += 4 * rows
    parts = [model.embed.weight] + [getattr(b, p).weight for b in model.blocks for p in PARTS] + [model.head.weight]
    for i, (p, (rows, columns), scale) in enumerate(zip(parts, shapes, scales, strict=True)):
        big = np.frombuffer(blob, np.int8, rows * columns, at).reshape(rows, columns) * scale[:, None]
        at += rows * columns
        big = torch.from_numpy(big.astype(np.float32))
        p.data = big if i == 0 else big.T[: p.shape[0]].contiguous()
    return model, Tokenizer.from_json(about["vocabulary"])


def export(model: GPT, tok: Tokenizer, folder: Path, name: str = "model") -> int:
    pairs = [squeeze(m) for m in matrices(model)]
    blob = b"".join(s.tobytes() for _, s in pairs) + b"".join(b.tobytes() for b, _ in pairs)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.bin").write_bytes(blob)
    c = model.c
    config = dict(vocab=c.vocab, context=c.context, layers=c.layers, heads=c.heads, width=c.width)
    (folder / f"{name}.json").write_text(json.dumps(dict(config=config, vocabulary=tok.to_json())))
    return len(blob)


if __name__ == "__main__":
    root = Path(__file__).parents[2]
    for folder in (root / "web" / "public", root / "src" / "wrongturn" / "data"):
        size = export(GPT.load(sys.argv[1]), Tokenizer.load(sys.argv[2]), folder)
        print(f"{folder}: {size:,} bytes")
