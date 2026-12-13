"""E1: NLL trên tập test (bit/ký tự); MDM dùng cận trên.

    python scripts/eval_nll.py [--windows 256 --mc 64]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lladamini.arm import arm_nll  # noqa: E402
from lladamini.data import WikiData  # noqa: E402
from lladamini.mdm import LN2, mdm_nll  # noqa: E402
from lladamini.model import default_device, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=256)
    ap.add_argument("--len", type=int, default=128)
    ap.add_argument("--mc", type=int, default=64)
    a = ap.parse_args()
    dev = default_device()
    test = WikiData(dev, "test")
    g = torch.Generator(device=dev).manual_seed(2025)
    x, _ = test.batch(a.windows, a.len, gen=g)
    rows = []
    for ck in sorted((ROOT / "ckpt").glob("wiki_*.pt")):
        model, meta = load(ck, dev)
        kind, size = meta["args"]["kind"], meta["args"]["size"]
        if kind == "arm":
            per = arm_nll(model, x) / a.len / LN2
            se = 0.0
        else:
            reps = torch.stack([mdm_nll(model, x, n_mc=a.mc // 4, generator=g) for _ in range(4)])
            per = reps.mean(0) / a.len / LN2
            se = (reps.mean(1) / a.len / LN2).std().item() / 2      # sai số chuẩn qua 4 lần
        tokens = meta["step"] * meta["args"]["batch"] * meta["args"]["len"]
        r = dict(name=ck.stem, kind=kind, size=size, n_params=meta["n_params"], steps=meta["step"],
                 tokens=tokens, flops=6 * meta["n_params"] * tokens,
                 test_bits=round(per.mean().item(), 4), mc_se=round(se, 4))
        rows.append(r)
        print(r)
    out = ROOT / "results" / "e1_test_nll.json"
    out.write_text(json.dumps(dict(windows=a.windows, len=a.len, mc=a.mc, rows=rows), indent=1))
    print("→", out)


if __name__ == "__main__":
    main()
