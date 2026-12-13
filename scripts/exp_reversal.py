"""E2: hỏi xuôi "» câu_i |", hỏi ngược "« câu_i+1 |".

Chỉ số: khớp nguyên câu, độ đúng ký tự (1 - Levenshtein / độ dài đáp án).

    python scripts/exp_reversal.py --data kieu400
"""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lladamini.arm import arm_generate  # noqa: E402
from lladamini.data import KieuData  # noqa: E402
from lladamini.mdm import mdm_generate  # noqa: E402
from lladamini.model import default_device, load  # noqa: E402
from lladamini.vocab import MASK, NEXT, PAD, PREV, SEP, decode, encode  # noqa: E402

DIRECTIONS = ("next", "prev")
TEN_HUONG = {"next": "xuôi", "prev": "ngược"}     # tên tiếng Việt để ghi ra bảng
HET_DAP_AN = (PAD, SEP, NEXT, PREV)               # gặp một trong số này là hết câu trả lời
ARM_NEW = 48                                      # số ký tự ARM sinh thêm sau câu lệnh


def lev(a: Sequence, b: Sequence) -> int:
    """Khoảng cách Levenshtein, quy hoạch động hai hàng."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def answer(ids: Sequence[int]) -> str:
    """Cắt phần sinh ra tại ký hiệu đặc biệt đầu tiên rồi giải mã."""
    out = []
    for i in ids:
        if i in HET_DAP_AN:
            break
        out.append(i)
    return decode(out).strip()


def pair_queries(lines: List[str], pairs: Sequence[int], direction: str) -> Tuple[list, List[str]]:
    """Cặp (câu i, câu i+1) → (danh sách câu hỏi, danh sách đáp án) theo hướng cần chấm."""
    if direction == "next":                        # cho câu i, đoán câu i+1
        return [("next", lines[i]) for i in pairs], [lines[i + 1] for i in pairs]
    return [("prev", lines[i + 1]) for i in pairs], [lines[i] for i in pairs]   # ngược lại


def _prompt_tokens(batch) -> List[List[int]]:
    """[» hoặc «] + câu đã cho + | — phần mồi của một lô câu hỏi."""
    return [[NEXT if d == "next" else PREV] + encode(given) + [SEP] for d, given in batch]


@torch.no_grad()
def ask(kind, model, queries, L, dev, steps=None, remasking="low_confidence", bs=64):
    """Hỏi mô hình bằng câu lệnh; trả về danh sách câu trả lời theo đúng thứ tự queries."""
    res = []
    for a in range(0, len(queries), bs):
        tok = _prompt_tokens(queries[a:a + bs])
        if kind == "mdm":
            # đệm [MASK] tới độ dài L, mở mỗi bước một ô cho câu lệnh ngắn nhất trong lô
            x = torch.tensor([t + [MASK] * (L - len(t)) for t in tok], device=dev)
            n_mask = L - min(len(t) for t in tok)
            out, _ = mdm_generate(model, x, steps=steps or n_mask, remasking=remasking)
            res += [answer(out[j, len(t):].tolist()) for j, t in enumerate(tok)]
        else:
            # ARM sinh tuần tự nên chạy từng câu một
            for t in tok:
                out, _ = arm_generate(model, torch.tensor([t], device=dev), ARM_NEW)
                res.append(answer(out[0, len(t):].tolist()))
    return res


def score(preds: Sequence[str], golds: Sequence[str]) -> Tuple[float, float]:
    """(% khớp nguyên câu, % đúng ký tự), làm tròn một chữ số."""
    n = len(golds)
    em = sum(p == g for p, g in zip(preds, golds)) / n
    ca = sum(max(0.0, 1 - lev(p, g) / len(g)) for p, g in zip(preds, golds)) / n
    return round(100 * em, 1), round(100 * ca, 1)


def _parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="kieu", help="thư mục dữ liệu trong data/: kieu hoặc kieu400")
    ap.add_argument("--mdm", default=None, help="mặc định ckpt/<data>_mdm_m.pt")
    ap.add_argument("--arm", default=None, help="mặc định ckpt/<data>_arm_m.pt")
    ap.add_argument("--n_train_check", type=int, default=300)
    ap.add_argument("--L", type=int, default=96)
    ap.add_argument("--only", choices=["mdm", "arm"], default=None,
                    help="chỉ chấm một mô hình; giữ nguyên dòng của mô hình kia trong e2_reversal.json")
    return ap.parse_args()


def _giu_ket_qua_cu(out: Path, models: dict):
    """Chế độ --only: đọc lại file cũ, bỏ các dòng của mô hình sắp chấm lại."""
    if not out.exists():
        return [], {}
    old = json.loads(out.read_text(encoding="utf-8"))
    table = [r for r in old["table"] if r["model"] not in models]
    examples = {k: v for k, v in old["examples"].items() if k.split("|")[0] not in models}
    return table, examples


def main():
    a = _parse_args()
    dev = default_device()
    a.mdm = a.mdm or str(ROOT / f"ckpt/{a.data}_mdm_m.pt")
    a.arm = a.arm or str(ROOT / f"ckpt/{a.data}_arm_m.pt")
    data = KieuData(dev, a.L, a.data)
    lines = data.lines
    sets = {"test": data.test_pairs, "train": data.train_pairs[: a.n_train_check]}
    models = {"MDM (LLaDA)": ("mdm", a.mdm), "ARM": ("arm", a.arm)}
    out = ROOT / "results" / ("e2_reversal.json" if a.data == "kieu" else f"e2_reversal_{a.data}.json")
    table, examples = [], {}
    if a.only:
        models = {k: v for k, v in models.items() if v[0] == a.only}
        table, examples = _giu_ket_qua_cu(out, models)

    for mname, (kind, path) in models.items():
        if not Path(path).exists():
            print("thiếu", path)
            continue
        model, _ = load(path, dev)
        for sname, pairs in sets.items():
            for direction in DIRECTIONS:
                q, gold = pair_queries(lines, pairs, direction)
                pred = ask(kind, model, q, a.L, dev)
                em, ca = score(pred, gold)
                row = dict(model=mname, pairs=sname, direction=TEN_HUONG[direction],
                           n=len(gold), exact_match=em, char_acc=ca)
                table.append(row)
                print(row, flush=True)
                examples[f"{mname}|{sname}|{direction}"] = [
                    dict(hoi=qq[1], dap_an=g, tra_loi=p) for qq, g, p in list(zip(q, gold, pred))[:8]]
    out.write_text(json.dumps(dict(table=table, examples=examples), ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", out)


if __name__ == "__main__":
    main()
