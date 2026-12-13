"""Kiểm tra phần E2 / E2b / E2c (hỏi xuôi, hỏi ngược, điền chỗ trống).

Không cần checkpoint: dùng mô hình "biết đáp án" tra theo câu lệnh.

    python tests/test_e2.py
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from exp_infill import build, cut, mdm_infill  # noqa: E402
from exp_reversal import answer, ask, lev, pair_queries, score  # noqa: E402
from exp_reverse_errors import phan_loai  # noqa: E402
from lladamini.data import instruction_row  # noqa: E402
from lladamini.vocab import MASK, NEXT, PAD, PREV, SEP, V_OUT, encode  # noqa: E402
from prepare_kieu import chia_cap, doc_cau_tho, thong_ke  # noqa: E402

ok = 0


def check(cond, msg):
    global ok
    assert cond, msg
    ok += 1
    print("  ✓", msg)


class Oracle(nn.Module):
    """Biết đáp án của từng câu lệnh: tra bảng theo phần mồi tới dấu | đầu tiên.

    Dùng được cho cả MDM (một hàng = câu lệnh + ô [MASK]) lẫn ARM (câu lệnh rồi
    sinh dần từng ký tự), vì cả hai đều giữ nguyên phần mồi ở đầu chuỗi.
    """

    def __init__(self, rows, L):
        super().__init__()
        self.bang = {}
        for r in rows:
            self.bang[self._khoa(r)] = r
        self.L = L

    @staticmethod
    def _khoa(ids):
        ids = [i for i in ids if i in range(0, 100)]
        if ids and ids[0] not in (NEXT, PREV):        # ARM thêm BOS ở đầu
            ids = ids[1:]
        k = ids.index(SEP) if SEP in ids else len(ids) - 1
        return tuple(ids[: k + 1])

    def forward(self, x):
        tgt = []
        for row in x.tolist():
            full = self.bang[self._khoa(row)]
            tgt.append((full + [PAD] * self.L)[: x.shape[1]])
        return 30.0 * nn.functional.one_hot(torch.tensor(tgt), V_OUT).float()


print("khoảng cách Levenshtein và điểm")
check(lev("kiều", "kiều") == 0, "hai câu giống nhau: khoảng cách 0")
check(lev("abc", "abd") == 1 and lev("abc", "") == 3, "đổi một ký tự: 1; xoá hết: bằng độ dài")
check(score(["a b", "x"], ["a b", "y"]) == (50.0, 50.0), "một câu đúng trên hai: khớp 50%, đúng ký tự 50%")
check(score(["sai hẳn rất dài"], ["ab"])[1] == 0.0, "trả lời dài quá không bị điểm âm (chặn ở 0)")

print("cắt câu trả lời")
check(answer(encode("trăm năm") + [PAD] + encode("thừa")) == "trăm năm", "dừng ở ô đệm ~")
check(answer(encode(" a b ") + [SEP]) == "a b", "dừng ở dấu | và bỏ khoảng trắng thừa")
check(answer([NEXT]) == "" and answer([]) == "", "không có gì để trả lời thì ra chuỗi rỗng")

print("dựng câu hỏi điền chỗ trống")
x, s = build("next", "trăm năm", 5)
check(x[s:s + 5] == [MASK] * 5 and x[s - 1] == SEP, "hỏi xuôi: ô trống nằm sau câu đã cho")
x, s = build("prev", "trăm năm", 5)
check(s == 0 and x[:5] == [MASK] * 5, "hỏi ngược: ô trống nằm trước câu đã cho")
check(len(build("next", "trăm năm", 7)[0]) == len(encode("trăm năm")) + 9, "độ dài dãy vào đúng n + 2 dấu |")

print("lấy câu trả lời từ vùng đã điền")
check(cut(encode("trăm năm"), "next", False) == "trăm năm", "chế độ biết độ dài: lấy cả vùng")
check(cut(encode("ab") + [SEP] + encode("cd"), "next", True) == "ab", "tự do, hỏi xuôi: lấy đoạn trước dấu |")
check(cut(encode("ab") + [SEP] + encode("cd"), "prev", True) == "cd", "tự do, hỏi ngược: lấy đoạn sau dấu |")
check(cut(encode("a b") + [SEP], "next", False) == "a b", "biết độ dài: dấu | lọt vào vẫn bỏ được")

print("dựng câu hỏi từ cặp câu")
lines = ["câu một", "câu hai", "câu ba"]
q, g = pair_queries(lines, [0, 1], "next")
check(q == [("next", "câu một"), ("next", "câu hai")] and g == ["câu hai", "câu ba"], "hỏi xuôi: cho câu i, đáp án câu i+1")
q, g = pair_queries(lines, [0, 1], "prev")
check(q == [("prev", "câu hai"), ("prev", "câu ba")] and g == ["câu một", "câu hai"], "hỏi ngược: cho câu i+1, đáp án câu i")

print("hỏi mô hình bằng câu lệnh (mô hình biết đáp án)")
L = 96
tho = ["trăm năm trong cõi người ta", "chữ tài chữ mệnh khéo là ghét nhau",
       "trải qua một cuộc bể dâu", "những điều trông thấy mà đau đớn lòng"]
pairs = [0, 1, 2]
rows = []
for d in ("next", "prev"):
    qs, gs = pair_queries(tho, pairs, d)
    rows += [instruction_row(d, given, gold, L)[0] for (_, given), gold in zip(qs, gs)]
oracle = Oracle(rows, L).eval()
for d in ("next", "prev"):
    qs, gs = pair_queries(tho, pairs, d)
    huong = "xuôi" if d == "next" else "ngược"
    check(ask("mdm", oracle, qs, L, torch.device("cpu")) == gs, f"MDM trả lời đúng cả 3 câu hỏi {huong}")
    check(ask("arm", oracle, qs, L, torch.device("cpu")) == gs, f"ARM trả lời đúng cả 3 câu hỏi {huong}")
qs, gs = pair_queries(tho, pairs, "next")
check(ask("mdm", oracle, qs, L, torch.device("cpu"), bs=1) == gs, "chia lô nhỏ không đổi câu trả lời")
check(ask("arm", oracle, qs, L, torch.device("cpu"), arm_bs=4) == gs, "ARM chạy theo lô vẫn đúng thứ tự câu trả lời")

print("điền chỗ trống (E2b)")
rows_fill = []
for d in ("next", "prev"):
    qs, gs = pair_queries(tho, pairs, d)
    for (_, given), gold in zip(qs, gs):
        n = len(encode(gold))
        x, s = build(d, given, n)
        full = list(x)
        full[s:s + n] = encode(gold)
        rows_fill.append(full)


class OracleFill(nn.Module):
    """Biết đáp án cho bài điền chỗ trống: tra theo phần không bị che."""

    def __init__(self, rows):
        super().__init__()
        self.bang = {tuple(i for i in r if i != MASK): r for r in rows}

    def forward(self, x):
        tgt = [self.bang[self._khoa(r)] for r in x.tolist()]
        return 30.0 * nn.functional.one_hot(torch.tensor(tgt), V_OUT).float()

    def _khoa(self, row):
        for key, full in self.bang.items():
            if len(full) == len(row) and all(a == b for a, b in zip(row, full) if a != MASK):
                return key
        raise KeyError(row)


of = OracleFill(rows_fill).eval()
for d in ("next", "prev"):
    qs, gs = pair_queries(tho, pairs, d)
    huong = "xuôi" if d == "next" else "ngược"
    check(mdm_infill(of, qs, gs, False, torch.device("cpu")) == gs, f"điền đúng cả 3 chỗ trống {huong} (biết độ dài)")

print("phân loại lỗi khi hỏi ngược (E2c)")
L4 = ["c0", "c1", "c2", "c3"]
r = phan_loai(["c0", "c3", "lạ"], [0, 1, 1], L4)   # đúng câu trước / nhầm sang câu sau / câu lạ
check(r["dung_cau_truoc"] == 1 and r["la_cau_sau"] == 1 and r["la_cau_co_trong_tho"] == 2,
      "đếm đúng: 1 đúng câu trước, 1 nhầm câu sau, 2 câu có trong bài")
check(r["dung_cau_truoc_pct"] == 33.3 and r["n"] == 3, "quy ra phần trăm đúng")
check(list(r)[0] == "n" and "n_pct" not in r, "cột n không bị nhân 100")

print("chuẩn bị dữ liệu (prepare_kieu)")
tmp = Path(__file__).with_name("_kieu_tam.txt")
tmp.write_text("1. Trăm năm trong cõi người ta\n2) Chữ tài chữ mệnh khéo là ghét nhau\n\nLỜI GIỚI THIỆU\n"
               "3. Trải qua một cuộc bể dâu\n", encoding="utf-8")
try:
    ls, bỏ = doc_cau_tho(tmp)
finally:
    tmp.unlink()
check(ls[0] == "trăm năm trong cõi người ta", "bỏ số thứ tự, viết thường, giữ dấu")
check(len(ls) == 3 and bỏ == 1, "giữ 3 câu lục bát, bỏ 1 dòng không phải thơ")
sp = chia_cap(100, 0.5, seed=0)
check(len(sp["test_pairs"]) == 49 and len(sp["train_pairs"]) == 50, "99 cặp chia 49 test / 50 train")
check(not set(sp["test_pairs"]) & set(sp["train_pairs"]), "train và test không giao nhau")
check(chia_cap(100, 0.5, seed=0) == sp and chia_cap(100, 0.5, seed=1) != sp, "cùng seed cho cùng cách chia")
info = thong_ke(ls, sp, bỏ, 0)
check(info["luc"] + info["bat"] == info["n_lines"], "số câu lục cộng câu bát bằng tổng số câu")

print("bộ dữ liệu đã tạo trong data/")
for ten in ("kieu", "kieu400"):
    d = ROOT / "data" / ten
    lines = json.loads((d / "lines.json").read_text(encoding="utf-8"))
    split = json.loads((d / "split.json").read_text(encoding="utf-8"))
    tr, te = set(split["train_pairs"]), set(split["test_pairs"])
    check(all(len(s.split()) in (6, 8) for s in lines), f"{ten}: mọi câu đều 6 hoặc 8 chữ")
    check(not tr & te and tr | te == set(range(len(lines) - 1)), f"{ten}: train/test chia hết các cặp, không chồng nhau")

print(f"\n{ok} phép kiểm đều đạt.")
