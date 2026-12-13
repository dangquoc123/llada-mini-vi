"""Nạp dữ liệu wiki / Kiều và tạo lô.

kieu: một nửa là đoạn thơ liền mạch, một nửa là câu lệnh » / « trên các cặp train.
"""
import json
from pathlib import Path

import numpy as np
import torch

from .vocab import NEXT, PAD, PREV, SEP, encode

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


class WikiData:
    def __init__(self, device, split="train"):
        self.x = torch.from_numpy(np.load(DATA / f"wiki_{split}.npy").astype(np.int64)).to(device)

    def batch(self, B, L, gen=None):
        start = torch.randint(0, self.x.numel() - L, (B,), device=self.x.device, generator=gen)
        x = self.x[start[:, None] + torch.arange(L, device=self.x.device)]
        return x, None                                   # mọi ô đều được che / tính mất mát


def instruction_row(direction, given, target, L):
    """Câu lệnh + câu trả lời + đệm tới L; eligible là phần trả lời."""
    p = [NEXT if direction == "next" else PREV] + encode(given) + [SEP]
    a = encode(target)
    row = (p + a + [PAD] * L)[:L]
    elig = [False] * len(p) + [True] * (L - len(p))
    return row, elig


class KieuData:
    def __init__(self, device, L=96, name="kieu"):
        d = DATA / name
        self.lines = json.loads((d / "lines.json").read_text(encoding="utf-8"))
        split = json.loads((d / "split.json").read_text(encoding="utf-8"))
        self.train_pairs = split["train_pairs"]          # chỉ số i: cặp (câu i, câu i+1)
        self.test_pairs = split["test_pairs"]
        stream = []
        for s in self.lines:
            stream += encode(s) + [SEP]
        self.stream = torch.tensor(stream, device=device)
        self.device, self.L = device, L

    def batch(self, B, L=None, gen=None):
        L = L or self.L
        g = gen
        n_poem = B // 2
        start = torch.randint(0, self.stream.numel() - L, (n_poem,), device=self.device, generator=g)
        poem = self.stream[start[:, None] + torch.arange(L, device=self.device)]
        rows, elig = [], []
        idx = torch.randint(0, len(self.train_pairs), (B - n_poem,), generator=None).tolist()
        dirs = torch.randint(0, 2, (B - n_poem,)).tolist()
        for j, d in zip(idx, dirs):
            i = self.train_pairs[j]
            if d == 0:
                r, e = instruction_row("next", self.lines[i], self.lines[i + 1], L)
            else:
                r, e = instruction_row("prev", self.lines[i + 1], self.lines[i], L)
            rows.append(r)
            elig.append(e)
        inst = torch.tensor(rows, device=self.device)
        x = torch.cat([poem, inst], 0)
        eligible = torch.cat([torch.ones_like(poem, dtype=torch.bool),
                              torch.tensor(elig, device=self.device)], 0)
        return x, eligible
