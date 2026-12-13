"""E3: viết tiếp 64 ký tự, so các cách lấy mẫu của MDM.

Số bước {8, 16, 32, 64} x che lại {random, low_confidence} x khối {không, 16}; ARM tham lam làm mốc.
Chỉ số: judge_bits (NLL dưới ARM cỡ l), valid_syl, distinct2, nfe.

    python scripts/exp_sampling.py
"""
import argparse
import collections
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lladamini.arm import arm_generate, arm_nll  # noqa: E402
from lladamini.data import WikiData  # noqa: E402
from lladamini.mdm import LN2, mdm_generate  # noqa: E402
from lladamini.model import default_device, load  # noqa: E402
from lladamini.vocab import CHARS, MASK, decode  # noqa: E402


@lru_cache(maxsize=1)
def syllable_vocab():
    """Build the training syllable vocabulary in memory without writing outside results/."""
    x = np.load(ROOT / "data" / "wiki_train.npy")
    text = "".join(np.array(CHARS)[x])
    cnt = collections.Counter(text.split())
    return frozenset(w for w, c in cnt.items() if c >= 5)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def require_file(path, description):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def display_path(path):
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def quality(gen_texts, vocab):
    valid = tot = 0
    d_num = d_den = 0
    for s in gen_texts:
        w = s.split()[1:-1]                    # bỏ âm tiết đầu/cuối có thể bị cắt
        valid += sum(x in vocab for x in w)
        tot += len(w)
        bg = list(zip(w, w[1:]))
        d_num += len(set(bg))
        d_den += len(bg)
    return 100 * valid / max(tot, 1), 100 * d_num / max(d_den, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mdm", default=str(ROOT / "ckpt/wiki_mdm_l.pt"))
    ap.add_argument("--judge", default=str(ROOT / "ckpt/wiki_arm_l.pt"))
    ap.add_argument("--n", type=positive_int, default=128)
    ap.add_argument("--prompt", type=positive_int, default=64)
    ap.add_argument("--gen", type=positive_int, default=64)
    a = ap.parse_args()
    require_file(ROOT / "data" / "wiki_train.npy", "Wikipedia training data")
    require_file(ROOT / "data" / "wiki_test.npy", "Wikipedia test data")
    require_file(a.mdm, "MDM checkpoint")
    require_file(a.judge, "ARM judge checkpoint")
    dev = default_device()
    vocab = syllable_vocab()
    g = torch.Generator(device=dev).manual_seed(7)
    test_data = WikiData(dev, "test")
    if test_data.x.numel() <= a.prompt + a.gen:
        raise ValueError(f"Wikipedia test data is too short for a sequence of length {a.prompt + a.gen}")
    x, _ = test_data.batch(a.n, a.prompt + a.gen, gen=g)
    P = a.prompt
    mdm, _ = load(a.mdm, dev)
    judge, _ = load(a.judge, dev)
    max_len = min(m.config["max_len"] for m in (mdm, judge))
    if P + a.gen > max_len:
        raise ValueError(f"--prompt + --gen ({P + a.gen}) exceeds checkpoint max_len ({max_len})")
    elig = torch.zeros_like(x, dtype=torch.bool)
    elig[:, P:] = True

    def measure(full, label, nfe, sec, extra):
        bits = (arm_nll(judge, full, elig) / a.gen / LN2).mean().item()
        texts = [decode(r[P:].tolist()) for r in full]
        v, d = quality(texts, vocab)
        row = dict(method=label, nfe=nfe, judge_bits=round(bits, 3), valid_syl=round(v, 1),
                   distinct2=round(d, 1), sec_per_batch=round(sec, 2), **extra)
        print(row, flush=True)
        return row, texts[:3]

    rows, samples = [], {}
    sampling_seed = 0
    # mốc: văn bản thật
    r, s = measure(x, "văn bản thật (test)", 0, 0.0, dict(kind="ref"))
    rows.append(r)
    samples[r["method"]] = s
    # ARM
    torch.manual_seed(sampling_seed)
    t0 = time.time()
    out, nfe = arm_generate(judge, x[:, :P], a.gen)
    r, s = measure(out, "ARM tham lam", nfe, time.time() - t0, dict(kind="arm"))
    rows.append(r)
    samples[r["method"]] = s
    # MDM
    start = x.clone()
    start[:, P:] = MASK
    for remask in ["random", "low_confidence"]:
        for block in [None, 16]:
            for steps in [8, 16, 32, 64]:
                torch.manual_seed(sampling_seed)
                t0 = time.time()
                out, nfe = mdm_generate(mdm, start, steps=steps, remasking=remask, block_len=block)
                label = f"MDM {remask} {'khối 16' if block else '1 khối'} {steps} bước"
                r, s = measure(out, label, nfe, time.time() - t0,
                               dict(kind="mdm", remasking=remask, block=block or a.gen, steps=steps))
                rows.append(r)
                samples[label] = s
    out_path = ROOT / "results" / "e3_sampling.json"
    args = vars(a).copy()
    args.update(mdm=display_path(a.mdm), judge=display_path(a.judge),
                data_seed=7, sampling_seed=sampling_seed)
    out_path.write_text(json.dumps(dict(args=args, rows=rows, samples=samples), ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print("→", out_path)


if __name__ == "__main__":
    main()
