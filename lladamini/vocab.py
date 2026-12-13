"""Bảng ký hiệu mức ký tự: 94 ký tự tiếng Việt + 6 ký hiệu đặc biệt."""
import unicodedata


def _bang_chu():
    thanh = ["́", "̀", "̉", "̃", "̣"]  # sắc, huyền, hỏi, ngã, nặng
    co_ban = list("abcdefghijklmnopqrstuvwxyz") + list("đăâêôơư")
    nguyen_am = "aăâeêioôơuưy"
    co_thanh = [unicodedata.normalize("NFC", v + t) for v in nguyen_am for t in thanh]
    chu = [" "] + co_ban + co_thanh
    assert all(len(c) == 1 for c in chu) and len(set(chu)) == len(chu)
    return chu


CHARS = _bang_chu()
N_CHARS = len(CHARS)                 # 94

SEP = N_CHARS + 0    # '|'  ngăn cách hai câu
NEXT = N_CHARS + 1   # '»'  hỏi câu sau
PREV = N_CHARS + 2   # '«'  hỏi câu trước
BOS = N_CHARS + 3    # '^'  đầu chuỗi cho ARM
PAD = N_CHARS + 4    # '~'  đệm sau câu trả lời (như EOS trong SFT của LLaDA)
MASK = N_CHARS + 5   # '_'  [MASK], không nằm trong đầu ra

V_IN = N_CHARS + 6   # 100 ký hiệu vào
V_OUT = N_CHARS + 5  # 99 ký hiệu ra (mọi thứ trừ MASK)

_HIEN = {SEP: "|", NEXT: "»", PREV: "«", BOS: "^", PAD: "~", MASK: "_"}
_IDX = {c: i for i, c in enumerate(CHARS)}
_IDX.update({v: k for k, v in _HIEN.items()})


def clean(s: str) -> str:
    """NFC, viết thường, ký tự ngoài bảng → dấu cách, gộp dấu cách."""
    s = unicodedata.normalize("NFC", s).lower()
    s = "".join(c if c in _IDX and _IDX[c] < N_CHARS else " " for c in s)
    return " ".join(s.split())


def encode(s: str, raw: bool = False) -> list:
    """raw=True: giữ nguyên ký hiệu đặc biệt | » « ^ ~ _ trong chuỗi."""
    if not raw:
        s = clean(s)
    return [_IDX[c] for c in s]


def decode(ids, strip_pad: bool = False) -> str:
    out = []
    for i in ids:
        i = int(i)
        if strip_pad and i == PAD:
            break
        out.append(CHARS[i] if i < N_CHARS else _HIEN[i])
    return "".join(out)
