"""Chuẩn bị dữ liệu Truyện Kiều cho E2.

Chỉ giữ câu lục, bát. Chia ngẫu nhiên 50/50 các cặp (câu i, câu i+1): cặp train có câu lệnh
» và «, cặp test chỉ xuất hiện trong văn bản thơ.

    python scripts/prepare_kieu.py data/kieu_raw.txt --n_lines 800 --out kieu400
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lladamini.vocab import clean  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test_frac", type=float, default=0.5)
    ap.add_argument("--n_lines", type=int, default=0, help="chỉ lấy N câu đầu (0 = cả bài)")
    ap.add_argument("--out", default="kieu", help="tên thư mục trong data/, vd. kieu400")
    a = ap.parse_args()
    lines, dropped = [], 0
    for raw in Path(a.src).read_text(encoding="utf-8").splitlines():
        raw = re.sub(r"^\s*\d+[.)]?\s*", "", raw)          # bỏ số thứ tự câu
        s = clean(raw)
        if len(s.split()) in (6, 8):
            lines.append(s)
        elif s:
            dropped += 1
    if a.n_lines:
        lines = lines[: a.n_lines]
    pairs = list(range(len(lines) - 1))
    rnd = random.Random(a.seed)
    rnd.shuffle(pairs)
    n_test = int(len(pairs) * a.test_frac)
    split = dict(test_pairs=sorted(pairs[:n_test]), train_pairs=sorted(pairs[n_test:]))
    out = ROOT / "data" / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "lines.json").write_text(json.dumps(lines, ensure_ascii=False, indent=0), encoding="utf-8")
    (out / "split.json").write_text(json.dumps(split), encoding="utf-8")
    luc = sum(len(s.split()) == 6 for s in lines)
    info = dict(n_lines=len(lines), luc=luc, bat=len(lines) - luc, dropped_non_verse=dropped,
                n_train_pairs=len(split["train_pairs"]), n_test_pairs=n_test,
                n_chars=sum(len(s) + 1 for s in lines), first=lines[:2], seed=a.seed)
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
