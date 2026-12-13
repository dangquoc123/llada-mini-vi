"""E2b: hỏi câu thơ bằng cách điền chỗ trống thay vì câu lệnh.

    xuôi : câu_i SEP [MASK]*n SEP
    ngược: [MASK]*n SEP câu_i+1 SEP

n = độ dài đáp án, hoặc 40 ô ở chế độ tự do.

    python scripts/exp_infill.py --data kieu400
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import List, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from exp_reversal import ARM_NEW, DIRECTIONS, TEN_HUONG, pair_queries, score  # noqa: E402
from lladamini.arm import arm_generate  # noqa: E402
from lladamini.data import KieuData  # noqa: E402
from lladamini.mdm import mdm_generate  # noqa: E402
from lladamini.model import default_device, load  # noqa: E402
from lladamini.vocab import MASK, SEP, decode, encode  # noqa: E402

FREE = 40            # số ô trống ở chế độ "tự do" (không cho biết độ dài đáp án)


def build(direction: str, given: str, n: int) -> Tuple[List[int], int]:
    """Dãy vào cho một câu hỏi điền chỗ trống → (dãy token, vị trí ô trống đầu tiên)."""
    g = encode(given)
    if direction == "next":
        return g + [SEP] + [MASK] * n + [SEP], len(g) + 1
    return [MASK] * n + [SEP] + g + [SEP], 0


def cut(ids: Sequence[int], direction: str, free: bool) -> str:
    """Lấy câu trả lời từ vùng đã điền."""
    if not free:
        return decode([i for i in ids if i != SEP]).strip()
    # chế độ tự do: mô hình có thể tự đặt dấu | giữa vùng trống, chỉ lấy đoạn sát câu đã cho
    parts: List[List[int]] = [[]]
    for i in ids:
        if i == SEP:
            parts.append([])
        else:
            parts[-1].append(i)
    seg = parts[0] if direction == "next" else parts[-1]
    return decode(seg).strip()


@torch.no_grad()
def mdm_infill(model, queries, golds, free, dev, bs=128):
    """queries: list (direction, given); gom theo độ dài để chạy theo lô."""
    groups = defaultdict(list)
    for k, ((d, given), gold) in enumerate(zip(queries, golds)):
        n = FREE if free else len(encode(gold))
        x, start = build(d, given, n)
        groups[(d, len(x), start, n)].append((k, x))
    res = [None] * len(queries)
    for (d, _, start, n), items in groups.items():
        for a in range(0, len(items), bs):
            chunk = items[a:a + bs]
            x = torch.tensor([t for _, t in chunk], device=dev)
            out, _ = mdm_generate(model, x, steps=n, remasking="low_confidence")
            for j, (k, _) in enumerate(chunk):
                res[k] = cut(out[j, start:start + n].tolist(), d, free)
    return res


@torch.no_grad()
def arm_forward(model, queries, dev):
    """ARM chỉ điền được về phía sau: câu đã cho + | rồi sinh tiếp."""
    res = []
    for _, given in queries:
        t = encode(given) + [SEP]
        out, _ = arm_generate(model, torch.tensor([t], device=dev), ARM_NEW)
        res.append(cut(out[0, len(t):].tolist(), "next", True))
    return res


def _cac_lan_chay(mdm, arm, q, gold, direction, dev):
    """Danh sách (tên mô hình, chế độ, hàm chạy) cho một hướng hỏi."""
    runs = [("MDM (LLaDA)", "biết độ dài", lambda: mdm_infill(mdm, q, gold, False, dev)),
            ("MDM (LLaDA)", "tự do", lambda: mdm_infill(mdm, q, gold, True, dev))]
    if arm is not None and direction == "next":
        runs.append(("ARM", "tự do", lambda: arm_forward(arm, q, dev)))
    return runs


def _parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="kieu400")
    ap.add_argument("--mdm", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--n_train_check", type=int, default=300)
    return ap.parse_args()


def main():
    a = _parse_args()
    dev = default_device()
    torch.manual_seed(0)
    data = KieuData(dev, 96, a.data)
    lines = data.lines
    sets = {"test": data.test_pairs, "train": data.train_pairs[: a.n_train_check]}
    mdm, _ = load(a.mdm or str(ROOT / f"ckpt/{a.data}_mdm_m.pt"), dev)
    arm_path = Path(a.arm or ROOT / f"ckpt/{a.data}_arm_m.pt")
    arm = load(str(arm_path), dev)[0] if arm_path.exists() else None
    table, examples = [], {}
    for sname, pairs in sets.items():
        for direction in DIRECTIONS:
            q, gold = pair_queries(lines, pairs, direction)
            for mname, mode, fn in _cac_lan_chay(mdm, arm, q, gold, direction, dev):
                pred = fn()
                em, ca = score(pred, gold)
                row = dict(model=mname, mode=mode, pairs=sname, direction=TEN_HUONG[direction],
                           n=len(gold), exact_match=em, char_acc=ca)
                table.append(row)
                print(row, flush=True)
                examples[f"{mname}|{mode}|{sname}|{direction}"] = [
                    dict(cho=qq[1], dap_an=g, dien=p) for qq, g, p in list(zip(q, gold, pred))[:8]]
    out = ROOT / "results" / f"e2_infill_{a.data}.json"
    out.write_text(json.dumps(dict(table=table, examples=examples, free_slot=FREE), ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("→", out)


if __name__ == "__main__":
    main()
