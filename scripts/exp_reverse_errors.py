"""E2c: khi hỏi ngược, câu trả lời là câu trước, câu sau hay một câu khác trong bài.

    python scripts/exp_reverse_errors.py --data kieu400
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from exp_reversal import ask  # noqa: E402
from lladamini.data import KieuData  # noqa: E402
from lladamini.model import default_device, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="kieu400")
    a = ap.parse_args()
    dev = default_device()
    data = KieuData(dev, 96, a.data)
    L, S = data.lines, set(data.lines)
    out = {}
    for kind in ("arm", "mdm"):
        model, _ = load(str(ROOT / f"ckpt/{a.data}_{kind}_m.pt"), dev)
        pairs = data.test_pairs
        pred = ask(kind, model, [("prev", L[i + 1]) for i in pairs], 96, dev)
        n = len(pred)
        row = dict(n=n,
                   dung_cau_truoc=sum(p == L[i] for p, i in zip(pred, pairs)),
                   la_cau_sau=sum(i + 2 < len(L) and p == L[i + 2] for p, i in zip(pred, pairs)),
                   la_cau_co_trong_tho=sum(p in S for p in pred))
        row.update({k + "_pct": round(100 * v / n, 1) for k, v in list(row.items()) if k != "n"})
        out["MDM (LLaDA)" if kind == "mdm" else "ARM"] = row
        print(kind, row, flush=True)
    p = ROOT / "results" / f"e2_reverse_errors_{a.data}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", p)


if __name__ == "__main__":
    main()
