"""E2: hỏi xuôi "» câu_i |", hỏi ngược "« câu_i+1 |".

Chỉ số: khớp nguyên câu, độ đúng ký tự (1 - Levenshtein / độ dài đáp án).

    python scripts/exp_reversal.py --data kieu400
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lladamini.arm import arm_generate  # noqa: E402
from lladamini.data import KieuData  # noqa: E402
from lladamini.mdm import mdm_generate  # noqa: E402
from lladamini.model import default_device, load  # noqa: E402
from lladamini.vocab import MASK, NEXT, PAD, PREV, SEP, decode, encode  # noqa: E402


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def answer(ids):
    out = []
    for i in ids:
        if i in (PAD, SEP, NEXT, PREV):
            break
        out.append(i)
    return decode(out).strip()


@torch.no_grad()
def ask(kind, model, queries, L, dev, steps=None, remasking="low_confidence", bs=64):
    res = []
    for a in range(0, len(queries), bs):
        prompts = [encode(given) for _, given in queries[a:a + bs]]
        tok = [[NEXT if d == "next" else PREV] + p + [SEP] for (d, _), p in zip(queries[a:a + bs], prompts)]
        if kind == "mdm":
            x = torch.tensor([t + [MASK] * (L - len(t)) for t in tok], device=dev)
            n_mask = L - min(len(t) for t in tok)
            out, _ = mdm_generate(model, x, steps=steps or n_mask, remasking=remasking)
            res += [answer(out[j, len(t):].tolist()) for j, t in enumerate(tok)]
        else:
            # gom theo độ dài câu lệnh để chạy theo lô
            for t in tok:
                out, _ = arm_generate(model, torch.tensor([t], device=dev), 48)
                res.append(answer(out[0, len(t):].tolist()))
    return res


def score(preds, golds):
    em = sum(p == g for p, g in zip(preds, golds)) / len(golds)
    ca = sum(max(0.0, 1 - lev(p, g) / len(g)) for p, g in zip(preds, golds)) / len(golds)
    return round(100 * em, 1), round(100 * ca, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="kieu", help="thư mục dữ liệu trong data/: kieu hoặc kieu400")
    ap.add_argument("--mdm", default=None, help="mặc định ckpt/<data>_mdm_m.pt")
    ap.add_argument("--arm", default=None, help="mặc định ckpt/<data>_arm_m.pt")
    ap.add_argument("--n_train_check", type=int, default=300)
    ap.add_argument("--L", type=int, default=96)
    ap.add_argument("--only", choices=["mdm", "arm"], default=None,
                    help="chỉ chấm một mô hình; giữ nguyên dòng của mô hình kia trong e2_reversal.json")
    a = ap.parse_args()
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
        if out.exists():
            old = json.loads(out.read_text(encoding="utf-8"))
            table = [r for r in old["table"] if r["model"] not in models]
            examples = {k: v for k, v in old["examples"].items() if k.split("|")[0] not in models}
    for mname, (kind, path) in models.items():
        if not Path(path).exists():
            print("thiếu", path)
            continue
        model, _ = load(path, dev)
        for sname, pairs in sets.items():
            for direction in ("next", "prev"):
                if direction == "next":
                    q = [("next", lines[i]) for i in pairs]
                    gold = [lines[i + 1] for i in pairs]
                else:
                    q = [("prev", lines[i + 1]) for i in pairs]
                    gold = [lines[i] for i in pairs]
                pred = ask(kind, model, q, a.L, dev)
                em, ca = score(pred, gold)
                row = dict(model=mname, pairs=sname, direction="xuôi" if direction == "next" else "ngược",
                           n=len(gold), exact_match=em, char_acc=ca)
                table.append(row)
                print(row, flush=True)
                examples[f"{mname}|{sname}|{direction}"] = [
                    dict(hoi=qq[1], dap_an=g, tra_loi=p) for qq, g, p in list(zip(q, gold, pred))[:8]]
    out.write_text(json.dumps(dict(table=table, examples=examples), ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", out)


if __name__ == "__main__":
    main()
