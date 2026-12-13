"""E2c: khi hỏi ngược, câu trả lời là câu trước, câu sau hay một câu khác trong bài.

    python scripts/exp_reverse_errors.py --data kieu400
"""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from exp_reversal import ask, pair_queries  # noqa: E402
from lladamini.data import KieuData  # noqa: E402
from lladamini.model import default_device, load  # noqa: E402

TEN_MO_HINH = {"arm": "ARM", "mdm": "MDM (LLaDA)"}   # thứ tự này là thứ tự khoá trong file kết quả
L = 96


def phan_loai(pred: Sequence[str], pairs: Sequence[int], lines: List[str]) -> dict:
    """Đếm câu trả lời đúng (câu trước), nhầm sang câu sau, hoặc bất kỳ câu nào có trong bài."""
    trong_tho = set(lines)
    row = dict(n=len(pred),
               dung_cau_truoc=sum(p == lines[i] for p, i in zip(pred, pairs)),
               la_cau_sau=sum(i + 2 < len(lines) and p == lines[i + 2] for p, i in zip(pred, pairs)),
               la_cau_co_trong_tho=sum(p in trong_tho for p in pred))
    row.update({k + "_pct": round(100 * v / row["n"], 1) for k, v in list(row.items()) if k != "n"})
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="kieu400")
    ap.add_argument("--size", default="m", help="cỡ checkpoint: ckpt/<data>_<kind>_<size>.pt")
    ap.add_argument("--limit", type=int, default=0, help="chỉ xét N cặp test đầu (0 = tất cả)")
    ap.add_argument("--out", default=None,
                    help="file kết quả; mặc định results/e2_reverse_errors_<data>.json")
    a = ap.parse_args()
    dev = default_device()
    data = KieuData(dev, L, a.data)
    pairs = data.test_pairs[: a.limit] if a.limit else data.test_pairs
    queries, _ = pair_queries(data.lines, pairs, "prev")
    out = {}
    for kind, mname in TEN_MO_HINH.items():
        model, _ = load(str(ROOT / f"ckpt/{a.data}_{kind}_{a.size}.pt"), dev)
        row = phan_loai(ask(kind, model, queries, L, dev), pairs, data.lines)
        out[mname] = row
        print(kind, row, flush=True)
    p = Path(a.out) if a.out else ROOT / "results" / f"e2_reverse_errors_{a.data}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", p)


if __name__ == "__main__":
    main()
