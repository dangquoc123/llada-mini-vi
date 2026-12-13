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
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return number


def parse_steps(value):
    try:
        steps = [int(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("steps must be comma-separated positive integers") from exc
    if not steps or any(step < 1 for step in steps) or len(set(steps)) != len(steps):
        raise argparse.ArgumentTypeError("steps must be unique positive integers")
    return steps


@torch.no_grad()
def infill(model, queries, golds, free, steps, remask, dev, bs=128):
    if len(queries) != len(golds) or not queries:
        raise ValueError("queries and golds must have the same non-zero length")
    if steps < 1 or bs < 1:
        raise ValueError("steps and batch size must be positive")
    if remask not in ("low_confidence", "random"):
        raise ValueError(f"unsupported remasking strategy: {remask}")
    groups = defaultdict(list)
    for k, ((d, given), gold) in enumerate(zip(queries, golds)):
        n = FREE if free else len(encode(gold))
        x, start = build(d, given, n)
        if len(x) > model.config["max_len"]:
            raise ValueError(f"infill sequence length {len(x)} exceeds checkpoint max_len "
                             f"({model.config['max_len']})")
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
    ap.add_argument("--data", choices=("kieu", "kieu400"), default="kieu400")
    ap.add_argument("--mdm", default=None, help="mặc định ckpt/<data>_mdm_m.pt")
    ap.add_argument("--steps", type=parse_steps, default=parse_steps("5,10,20,40"))
    ap.add_argument("--seeds", type=positive_int, default=3,
                    help="số seed cho remasking random")
    ap.add_argument("--seed", type=nonnegative_int, default=0,
                    help="seed đầu tiên; các seed random tiếp theo tăng tuần tự")
    a = ap.parse_args()
    dev = default_device()
    data_dir = ROOT / "data" / a.data
    if not (data_dir / "lines.json").is_file() or not (data_dir / "split.json").is_file():
        raise FileNotFoundError(f"Missing Kiều data files in {data_dir}")
    mdm_path = Path(a.mdm or ROOT / f"ckpt/{a.data}_mdm_m.pt")
    if not mdm_path.is_file():
        raise FileNotFoundError(f"Missing MDM checkpoint: {mdm_path}")
    data = KieuData(dev, 96, a.data)
    lines, pairs = data.lines, data.test_pairs
    if not pairs:
        raise ValueError(f"No test pairs found in {data_dir / 'split.json'}")
    if any(index < 0 or index + 1 >= len(lines) for index in pairs):
        raise ValueError(f"Test split contains an invalid line-pair index: {data_dir / 'split.json'}")
    mdm, _ = load(str(mdm_path), dev)
    table = []
    for direction in ("prev", "next"):
        if direction == "next":
            q, gold = [("next", lines[i]) for i in pairs], [lines[i + 1] for i in pairs]
        else:
            q, gold = [("prev", lines[i + 1]) for i in pairs], [lines[i] for i in pairs]
        for free in (True, False):
            for steps in a.steps:
                for remask in ("low_confidence", "random"):
                    seeds = [a.seed] if remask == "low_confidence" else [
                        a.seed + offset for offset in range(a.seeds)
                    ]
                    ems, cas, nfe_values = [], [], []
                    for s in seeds:
                        torch.manual_seed(s)
                        pred, nfe = infill(mdm, q, gold, free, steps, remask, dev)
                        em, ca = score(pred, gold)
                        ems.append(em)
                        cas.append(ca)
                        nfe_values.append(nfe)
                    row = dict(direction="xuôi" if direction == "next" else "ngược",
                               mode="tự do" if free else "biết độ dài", steps=steps,
                               nfe=round(sum(nfe_values) / len(nfe_values), 1),
                               remasking=remask, seeds=len(seeds), seed_values=seeds, n=len(gold),
                               exact_match=round(sum(ems) / len(ems), 1), em_min=min(ems), em_max=max(ems),
                               char_acc=round(sum(cas) / len(cas), 1))
                    table.append(row)
                    print(row, flush=True)
    out = ROOT / "results" / f"e3b_infill_remask_{a.data}.json"
    out.write_text(json.dumps(dict(
        args=dict(data=a.data, mdm=str(mdm_path), steps=a.steps, seeds=a.seeds, seed=a.seed),
        table=table,
        free_slot=FREE,
    ), ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", out)


if __name__ == "__main__":
    main()
