"""Dựng dữ liệu ký tự Wikipedia tiếng Việt (kiểu text8).

NFC, viết thường, ký tự ngoài bảng thành dấu cách, bỏ trang đổi hướng; chia 90/5/5.

    python scripts/prepare_wiki.py --from_gz data/wiki_vi_clean.txt.gz
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lladamini.vocab import CHARS, clean  # noqa: E402

DEFAULT_SRC = Path.home() / "Documents/workspace/toanquoc-ocr-vietnamese/data/corpus/vi_wiki.txt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--from_gz", default=None, help="dựng lại từ bản đã làm sạch trong repo")
    ap.add_argument("--max_chars", type=int, default=30_000_000)
    a = ap.parse_args()
    out = ROOT / "data"
    out.mkdir(exist_ok=True)

    if a.from_gz:
        text = gzip.open(a.from_gz, "rt", encoding="utf-8").read()
        src = a.from_gz
    else:
        sents, n = [], 0
        with open(a.src, encoding="utf-8") as f:
            for line in f:
                if line.startswith("đổi ") or line.lower().startswith("#đổi"):
                    continue
                s = clean(line)
                if len(s) >= 8:
                    sents.append(s)
                    n += len(s) + 1
                    if n >= a.max_chars:
                        break
        text = " ".join(sents)[: a.max_chars]
        src = a.src
        with gzip.open(out / "wiki_vi_clean.txt.gz", "wt", encoding="utf-8", compresslevel=9) as g:
            g.write(text)

    code = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    lut = np.full(int(code.max()) + 1, 255, dtype=np.uint8)
    for i, c in enumerate(CHARS):
        lut[ord(c)] = i
    x = lut[code]
    assert (x != 255).all()
    n = len(x)
    a1, a2 = int(n * 0.90), int(n * 0.95)
    for name, part in [("train", x[:a1]), ("val", x[a1:a2]), ("test", x[a2:])]:
        np.save(out / f"wiki_{name}.npy", part)
    p = np.bincount(x, minlength=len(CHARS)) / n
    stats = dict(source=str(src), n_chars=n, train=a1, val=a2 - a1, test=n - a2, K=len(CHARS),
                 unigram_entropy_bits=round(float(-(p[p > 0] * np.log2(p[p > 0])).sum()), 4),
                 sample=text[:200])
    (out / "wiki_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
