"""E3b: mở ô tin nhất / ngẫu nhiên khi điền câu Kiều.

    python scripts/exp_infill_remask.py
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from exp_infill import FREE, build, cut  # noqa: E402
from exp_reversal import score  # noqa: E402
from lladamini.data import KieuData  # noqa: E402
from lladamini.mdm import mdm_generate  # noqa: E402
from lladamini.model import default_device, load  # noqa: E402
from lladamini.vocab import encode  # noqa: E402


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("giá trị phải là số nguyên dương")
    return value


def step_list(value):
    try:
        steps = [int(s.strip()) for s in value.split(",") if s.strip()]
    except ValueError as ex:
        raise argparse.ArgumentTypeError("steps phải là danh sách số nguyên cách nhau bởi dấu phẩy") from ex
    if not steps or any(s < 1 for s in steps):
        raise argparse.ArgumentTypeError("steps phải chứa ít nhất một số nguyên dương")
    return steps


@torch.no_grad()
def infill(model, queries, golds, free, steps, remask, dev, bs=128):
    if steps < 1:
        raise ValueError("steps phải là số nguyên dương")
    if bs < 1:
        raise ValueError("bs phải là số nguyên dương")
    if len(queries) == 0:
        return [], 0.0
    groups = defaultdict(list)
    for k, ((d, given), gold) in enumerate(zip(queries, golds)):
        n = FREE if free else len(encode(gold))
        x, start = build(d, given, n)
        groups[(d, len(x), start, n)].append((k, x))
    res, nfe_tot = [None] * len(queries), 0
    for (d, _, start, n), items in groups.items():
        for a in range(0, len(items), bs):
            chunk = items[a:a + bs]
            x = torch.tensor([t for _, t in chunk], device=dev)
            out, nfe = mdm_generate(model, x, steps=min(steps, n), remasking=remask)
            nfe_tot += nfe * len(chunk)
            for j, (k, _) in enumerate(chunk):
                res[k] = cut(out[j, start:start + n].tolist(), d, free)
    return res, nfe_tot / len(queries)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="kieu400")
    ap.add_argument("--steps", type=step_list, default=step_list("5,10,20,40"))
    ap.add_argument("--seeds", type=positive_int, default=3)
    a = ap.parse_args()
    dev = default_device()
    data = KieuData(dev, 96, a.data)
    lines, pairs = data.lines, data.test_pairs
    mdm, _ = load(str(ROOT / f"ckpt/{a.data}_mdm_m.pt"), dev)
    table = []
    for direction in ("prev", "next"):
        if direction == "next":
            q, gold = [("next", lines[i]) for i in pairs], [lines[i + 1] for i in pairs]
        else:
            q, gold = [("prev", lines[i + 1]) for i in pairs], [lines[i] for i in pairs]
        for free in (True, False):
            for steps in a.steps:
                for remask in ("low_confidence", "random"):
                    seeds = [0] if remask == "low_confidence" else list(range(a.seeds))
                    ems, cas = [], []
                    for s in seeds:
                        torch.manual_seed(s)
                        pred, nfe = infill(mdm, q, gold, free, steps, remask, dev)
                        em, ca = score(pred, gold)
                        ems.append(em)
                        cas.append(ca)
                    row = dict(direction="xuôi" if direction == "next" else "ngược",
                               mode="tự do" if free else "biết độ dài", steps=steps, nfe=round(nfe, 1),
                               remasking=remask, seeds=len(seeds), n=len(gold),
                               exact_match=round(sum(ems) / len(ems), 1), em_min=min(ems), em_max=max(ems),
                               char_acc=round(sum(cas) / len(cas), 1))
                    table.append(row)
                    print(row, flush=True)
    out = ROOT / "results" / f"e3b_infill_remask_{a.data}.json"
    out.write_text(json.dumps(dict(table=table, free_slot=FREE), ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", out)


if __name__ == "__main__":
    main()
