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
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lladamini.vocab import clean  # noqa: E402

VERSE_LEN = (6, 8)                       # lục bát: câu 6 chữ xen câu 8 chữ
STT = re.compile(r"^\s*\d+[.)]?\s*")     # số thứ tự câu ở đầu dòng


def doc_cau_tho(src: Path) -> Tuple[List[str], int]:
    """Đọc file thô → (danh sách câu lục bát đã làm sạch, số dòng không phải thơ)."""
    lines: List[str] = []
    dropped = 0
    for raw in src.read_text(encoding="utf-8").splitlines():
        s = clean(STT.sub("", raw))
        if len(s.split()) in VERSE_LEN:
            lines.append(s)
        elif s:
            dropped += 1
    return lines, dropped


def chia_cap(n_lines: int, test_frac: float, seed: int) -> Dict[str, List[int]]:
    """Trộn chỉ số cặp (câu i, câu i+1) rồi cắt test_frac đầu làm tập test."""
    pairs = list(range(n_lines - 1))
    random.Random(seed).shuffle(pairs)
    n_test = int(len(pairs) * test_frac)
    return dict(test_pairs=sorted(pairs[:n_test]), train_pairs=sorted(pairs[n_test:]))


def thong_ke(lines: List[str], split: Dict[str, List[int]], dropped: int, seed: int) -> dict:
    """Vài con số để kiểm tra nhanh bộ dữ liệu vừa tạo."""
    luc = sum(len(s.split()) == 6 for s in lines)
    return dict(n_lines=len(lines), luc=luc, bat=len(lines) - luc, dropped_non_verse=dropped,
                n_train_pairs=len(split["train_pairs"]), n_test_pairs=len(split["test_pairs"]),
                n_chars=sum(len(s) + 1 for s in lines), first=lines[:2], seed=seed)


def ghi_json(path: Path, obj, indent=None) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=indent), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test_frac", type=float, default=0.5)
    ap.add_argument("--n_lines", type=int, default=0, help="chỉ lấy N câu đầu (0 = cả bài)")
    ap.add_argument("--out", default="kieu", help="tên thư mục trong data/, vd. kieu400")
    a = ap.parse_args()

    lines, dropped = doc_cau_tho(Path(a.src))
    if a.n_lines:
        lines = lines[: a.n_lines]
    split = chia_cap(len(lines), a.test_frac, a.seed)
    info = thong_ke(lines, split, dropped, a.seed)

    out = ROOT / "data" / a.out
    out.mkdir(parents=True, exist_ok=True)
    ghi_json(out / "lines.json", lines, indent=0)
    ghi_json(out / "split.json", split)
    ghi_json(out / "info.json", info, indent=2)
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
