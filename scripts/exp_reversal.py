"""E2: hỏi xuôi "» câu_i |", hỏi ngược "« câu_i+1 |".

Chỉ số: khớp nguyên câu, độ đúng ký tự (1 - Levenshtein / độ dài đáp án).

    python scripts/exp_reversal.py --data kieu400
"""
import argparse
import json
import random
import sys
import time
import unicodedata
from collections import defaultdict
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
VERSE_LEN = (6, 8)                                # câu lục, câu bát
THANH = "\u0300\u0301\u0303\u0309\u0323"         # huyền, sắc, ngã, hỏi, nặng
VAN_THONG = str.maketrans("ăâêôơưy", "aaeooui")  # gộp nguyên âm vần thông
PHU_AM_DAU = ("ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "qu", "th", "tr",
              "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x")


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


def _arm_answers(model, tok: List[List[int]], dev, arm_bs: int) -> List[str]:
    """ARM trả lời cả lô. arm_bs > 1: gom các câu lệnh cùng độ dài để sinh song song.

    Gom theo độ dài nên mỗi câu vẫn thấy đúng phần mồi của nó, không cần đệm.
    Mặc định arm_bs = 1 (từng câu một) để kết quả trùng khít bản đã báo cáo; đặt
    lớn hơn thì nhanh hơn nhiều, sai khác nếu có chỉ đến từ thứ tự cộng số thực.
    """
    if arm_bs <= 1:
        out = []
        for t in tok:
            y, _ = arm_generate(model, torch.tensor([t], device=dev), ARM_NEW)
            out.append(answer(y[0, len(t):].tolist()))
        return out
    theo_do_dai = defaultdict(list)
    for j, t in enumerate(tok):
        theo_do_dai[len(t)].append((j, t))
    res: List[str] = [""] * len(tok)
    for n, items in theo_do_dai.items():
        for a in range(0, len(items), arm_bs):
            chunk = items[a:a + arm_bs]
            y, _ = arm_generate(model, torch.tensor([t for _, t in chunk], device=dev), ARM_NEW)
            for r, (j, _) in enumerate(chunk):
                res[j] = answer(y[r, n:].tolist())
    return res


@torch.no_grad()
def ask(kind, model, queries, L, dev, steps=None, remasking="low_confidence", bs=64, arm_bs=1):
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
            res += _arm_answers(model, tok, dev, arm_bs)
    return res


def _wilson(k: int, n: int, z: float = 1.96) -> float:
    """Nửa bề rộng khoảng tin cậy 95% cho tỉ lệ (Wilson), tính theo %."""
    if n == 0:
        return 0.0
    p = k / n
    nua = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / (1 + z * z / n)
    return round(100 * nua, 1)


def _ci_trung_binh(vals: Sequence[float], z: float = 1.96) -> float:
    """Nửa bề rộng khoảng tin cậy 95% cho trung bình, tính theo %."""
    n = len(vals)
    if n < 2:
        return 0.0
    tb = sum(vals) / n
    sd = (sum((v - tb) ** 2 for v in vals) / (n - 1)) ** 0.5
    return round(100 * z * sd / n ** 0.5, 1)


def _phan_van(tu: str) -> str:
    """Phần vần của một tiếng: bỏ dấu thanh, bỏ phụ âm đầu, gộp nguyên âm vần thông.

    Thơ lục bát cho phép vần thông (nhau / dâu), nên a-ă-â, e-ê, o-ô-ơ, u-ư,
    i-y được coi là cùng một vần.
    """
    khong_thanh = "".join(c for c in unicodedata.normalize("NFD", tu) if c not in THANH)
    tu = unicodedata.normalize("NFC", khong_thanh)
    for pa in PHU_AM_DAU:                      # danh sách đã xếp dài trước ngắn sau
        if tu.startswith(pa) and len(tu) > len(pa):
            tu = tu[len(pa):]
            break
    return tu.translate(VAN_THONG)


def van_khop(pred: str, gold: str) -> bool:
    """Câu trả lời có gieo đúng vần của đáp án không (so chữ cuối, cho phép vần thông).

    Không dùng luật lục bát chặt: đối chiếu thử trên chính Truyện Kiều cho thấy
    luật "chữ cuối câu bát vần chữ cuối câu lục kế tiếp" chỉ đúng 66% vì Kiều
    gieo vần thông rất rộng (xanh / minh, hai / trời). Quy chiếu theo đáp án nên
    luôn nhất quán với dữ liệu.
    """
    p, g = pred.split(), gold.split()
    return bool(p) and bool(g) and _phan_van(p[-1]) == _phan_van(g[-1])


def chi_so_them(preds: Sequence[str], golds: Sequence[str]) -> dict:
    """Chỉ số phụ: sai số 95% của hai chỉ số chính, đúng số chữ, đúng vần."""
    n = len(golds)
    dung_chu = sum(len(p.split()) == len(g.split()) for p, g in zip(preds, golds))
    van = sum(van_khop(p, g) for p, g in zip(preds, golds))
    ca = [max(0.0, 1 - lev(p, g) / len(g)) for p, g in zip(preds, golds)]
    return dict(em_ci=_wilson(sum(p == g for p, g in zip(preds, golds)), n),
                char_acc_ci=_ci_trung_binh(ca),
                dung_so_chu=round(100 * dung_chu / n, 1),
                dung_van=round(100 * van / n, 1))


def score(preds: Sequence[str], golds: Sequence[str]) -> Tuple[float, float]:
    """(% khớp nguyên câu, % đúng ký tự), làm tròn một chữ số."""
    n = len(golds)
    em = sum(p == g for p, g in zip(preds, golds)) / n
    ca = sum(max(0.0, 1 - lev(p, g) / len(g)) for p, g in zip(preds, golds)) / n
    return round(100 * em, 1), round(100 * ca, 1)


def dong_moc(lines: List[str], sets: dict, seed: int = 0) -> List[dict]:
    """Hai mốc so sánh không cần mô hình, để đọc các con số kia cho đúng tầm.

    "lặp câu đã cho": trả lời bằng chính câu hỏi. "câu ngẫu nhiên": bốc một câu
    bất kỳ trong bài. Mốc thứ hai cho biết mức đúng ký tự của việc đoán bừa một
    câu thơ tiếng Việt đúng thể lục bát.
    """
    rnd = random.Random(seed)
    rows = []
    for ten, moc in (("Mốc: lặp câu đã cho", "lap"), ("Mốc: câu ngẫu nhiên", "ngau")):
        for sname, pairs in sets.items():
            for direction in DIRECTIONS:
                q, gold = pair_queries(lines, pairs, direction)
                pred = [qq[1] for qq in q] if moc == "lap" else [rnd.choice(lines) for _ in gold]
                em, ca = score(pred, gold)
                rows.append(dict(model=ten, pairs=sname, direction=TEN_HUONG[direction],
                                 n=len(gold), exact_match=em, char_acc=ca, **chi_so_them(pred, gold)))
    return rows


def meta(a, **them) -> dict:
    """Ghi lại bối cảnh lần chạy để sau này biết số nào từ checkpoint nào."""
    try:
        import subprocess
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        commit = None
    return dict(data=a.data, luc=time.strftime("%Y-%m-%d %H:%M"), commit=commit, **them)


def _parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="kieu", help="thư mục dữ liệu trong data/: kieu hoặc kieu400")
    ap.add_argument("--mdm", default=None, help="mặc định ckpt/<data>_mdm_m.pt")
    ap.add_argument("--arm", default=None, help="mặc định ckpt/<data>_arm_m.pt")
    ap.add_argument("--n_train_check", type=int, default=300)
    ap.add_argument("--L", type=int, default=96)
    ap.add_argument("--only", choices=["mdm", "arm"], default=None,
                    help="chỉ chấm một mô hình; giữ nguyên dòng của mô hình kia trong e2_reversal.json")
    ap.add_argument("--limit", type=int, default=0,
                    help="chỉ chấm N cặp đầu mỗi tập (0 = tất cả), dùng khi chạy thử")
    ap.add_argument("--baseline", action="store_true",
                    help="chấm thêm hai mốc không dùng mô hình (lặp câu đã cho / câu ngẫu nhiên)")
    ap.add_argument("--arm_bs", type=int, default=1,
                    help="số câu ARM sinh song song; 1 = từng câu một như bản báo cáo")
    ap.add_argument("--out", default=None,
                    help="file kết quả; mặc định results/e2_reversal[_<data>].json")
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
    if a.limit:
        sets = {k: v[: a.limit] for k, v in sets.items()}
    models = {"MDM (LLaDA)": ("mdm", a.mdm), "ARM": ("arm", a.arm)}
    out = Path(a.out) if a.out else \
        ROOT / "results" / ("e2_reversal.json" if a.data == "kieu" else f"e2_reversal_{a.data}.json")
    table, examples = [], {}
    if a.only:
        models = {k: v for k, v in models.items() if v[0] == a.only}
        table, examples = _giu_ket_qua_cu(out, models)

    if a.baseline:
        for row in dong_moc(lines, sets):
            table.append(row)
            print(row, flush=True)
    for mname, (kind, path) in models.items():
        if not Path(path).exists():
            print("thiếu", path)
            continue
        model, _ = load(path, dev)
        for sname, pairs in sets.items():
            for direction in DIRECTIONS:
                q, gold = pair_queries(lines, pairs, direction)
                t0 = time.time()
                pred = ask(kind, model, q, a.L, dev, arm_bs=a.arm_bs)
                em, ca = score(pred, gold)
                row = dict(model=mname, pairs=sname, direction=TEN_HUONG[direction],
                           n=len(gold), exact_match=em, char_acc=ca,
                           **chi_so_them(pred, gold))
                table.append(row)
                print(row, f"({time.time() - t0:.1f}s)", flush=True)
                examples[f"{mname}|{sname}|{direction}"] = [
                    dict(hoi=qq[1], dap_an=g, tra_loi=p) for qq, g, p in list(zip(q, gold, pred))[:8]]
    ghi = dict(table=table, examples=examples,
               meta=meta(a, mdm=Path(a.mdm).name, arm=Path(a.arm).name, L=a.L, limit=a.limit, arm_bs=a.arm_bs))
    out.write_text(json.dumps(ghi, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", out)


if __name__ == "__main__":
    main()
