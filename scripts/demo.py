"""Demo dòng lệnh.

    python scripts/demo.py --pair 7 --trace
    python scripts/demo.py --wiki "việt nam là một quốc gia"

Cần ckpt/kieu400_{mdm,arm}_m.pt, thêm ckpt/wiki_mdm_l.pt nếu dùng --wiki.
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from exp_infill import FREE, build, cut  # noqa: E402
from exp_reversal import ask  # noqa: E402
from lladamini.data import KieuData  # noqa: E402
from lladamini.mdm import _split_counts  # noqa: E402
from lladamini.model import default_device, load  # noqa: E402
from lladamini.vocab import MASK, SEP, decode, encode  # noqa: E402


def show(ids):
    return "".join("_" if i == MASK else ("|" if i == SEP else decode([i])) for i in ids)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


@torch.no_grad()
def trace_fill(model, x, lo, hi, remasking="low_confidence", every=1):
    """Mở ô tin nhất, một ô mỗi bước, in vùng [lo, hi) sau mỗi `every` bước."""
    if x.ndim != 2 or x.shape[0] != 1:
        raise ValueError("trace_fill expects exactly one sequence")
    if not 0 <= lo <= hi <= x.shape[1]:
        raise ValueError("trace range must lie within the input sequence")
    if remasking not in ("low_confidence", "random"):
        raise ValueError(f"unsupported remasking strategy: {remasking}")
    if every < 1:
        raise ValueError("every must be positive")
    x = x.clone()
    n = int((x == MASK).sum())
    if n == 0:
        return x
    counts = _split_counts((x == MASK).sum(1), n)
    for i in range(n):
        logits = model(x).float()
        pred = logits.argmax(-1)
        conf = (F.softmax(logits, -1).gather(-1, pred[..., None]).squeeze(-1) if remasking == "low_confidence"
                else torch.rand_like(pred, dtype=torch.float))
        conf = torch.where(x == MASK, conf, torch.full_like(conf, -1e9))
        top = conf.argsort(1, descending=True)[0, : int(counts[0, i])]
        x[0, top] = pred[0, top]
        if (i + 1) % every == 0 or i == n - 1:
            print(f"  bước {i + 1:3d}: {show(x[0, lo:hi].tolist())}")
    return x


def kieu(a, dev):
    data = KieuData(dev, 96, a.data)
    if not 0 <= a.pair < len(data.test_pairs):
        raise ValueError(f"--pair must be between 0 and {len(data.test_pairs) - 1}")
    i = data.test_pairs[a.pair]
    prev, nxt = data.lines[i], data.lines[i + 1]
    mdm, _ = load(str(a.mdm or ROOT / f"ckpt/{a.data}_mdm_m.pt"), dev)
    arm, _ = load(str(a.arm or ROOT / f"ckpt/{a.data}_arm_m.pt"), dev)
    print(f"\nCặp test #{a.pair} (mô hình chưa từng được HỎI cặp này, chỉ đọc nó trong bài thơ)")
    print(f"  câu i   : {prev}\n  câu i+1 : {nxt}\n")
    print("1) Hỏi bằng câu lệnh")
    for kind, model in (("arm", arm), ("mdm", mdm)):
        f = ask(kind, model, [("next", prev)], 96, dev)[0]
        b = ask(kind, model, [("prev", nxt)], 96, dev)[0]
        print(f"  {kind.upper()}  » câu sau  : {f!r:40s} {'ĐÚNG' if f == nxt else 'sai'}")
        print(f"  {kind.upper()}  « câu trước: {b!r:40s} {'ĐÚNG' if b == prev else 'sai'}")
    print("\n2) Điền chỗ trống trong văn bản thơ:  [MASK]×40 | câu i+1 |   (ARM không làm được)")
    x, start = build("prev", nxt, FREE)
    x = torch.tensor([x], device=dev)
    if a.trace:
        out = trace_fill(mdm, x, 0, len(x[0]), every=a.every)
    else:
        from lladamini.mdm import mdm_generate
        out, _ = mdm_generate(mdm, x, steps=FREE)
    got = cut(out[0, start:start + FREE].tolist(), "prev", True)
    print(f"  MDM điền câu trước: {got!r}  {'ĐÚNG' if got == prev else 'sai'}")


def wiki(a, dev):
    mdm, _ = load(str(ROOT / "ckpt/wiki_mdm_l.pt"), dev)
    p = encode(a.wiki)
    x = torch.tensor([p + [MASK] * 64], device=dev)
    print(f"\nMDM cỡ l viết tiếp 64 ký tự sau: {a.wiki!r}  (che lại {a.remasking})")
    trace_fill(mdm, x, len(p), len(p) + 64, remasking=a.remasking, every=a.every)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=int, default=0)
    ap.add_argument("--data", choices=("kieu", "kieu400"), default="kieu400")
    ap.add_argument("--mdm", default=None, help="mặc định ckpt/<data>_mdm_m.pt")
    ap.add_argument("--arm", default=None, help="mặc định ckpt/<data>_arm_m.pt")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--every", type=positive_int, default=4, help="in sau mỗi bao nhiêu bước")
    ap.add_argument("--wiki", default=None)
    ap.add_argument("--remasking", default="random", choices=["random", "low_confidence"])
    a = ap.parse_args()
    dev = default_device()
    torch.manual_seed(0)
    wiki(a, dev) if a.wiki else kieu(a, dev)


if __name__ == "__main__":
    main()
