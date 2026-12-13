"""Huấn luyện MDM hoặc ARM.

    python scripts/train.py --kind mdm --size m --task wiki --steps 6000
    python scripts/train.py --kind arm --size m --task kieu400 --len 96 --steps 4000

Lưu ckpt/<name>.pt và results/logs/<name>.json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lladamini.arm import arm_loss, arm_nll  # noqa: E402
from lladamini.data import KieuData, WikiData  # noqa: E402
from lladamini.mdm import LN2, mdm_loss, mdm_nll  # noqa: E402
from lladamini.model import build, default_device  # noqa: E402

LR = {"xs": 1e-3, "s": 8e-4, "m": 6e-4, "l": 4e-4}


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["mdm", "arm"], required=True)
    p.add_argument("--size", choices=list(LR), default="m")
    p.add_argument("--task", choices=["wiki", "kieu", "kieu400"], default="wiki")
    p.add_argument("--name", default=None)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--len", type=int, default=128)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_windows", type=int, default=128)
    p.add_argument("--eval_mc", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", choices=["none", "bf16"], default="bf16")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def lr_at(step, a, lr):
    if step < a.warmup:
        return lr * (step + 1) / a.warmup
    prog = (step - a.warmup) / max(1, a.steps - a.warmup)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))   # cosine về 10%


@torch.no_grad()
def evaluate(model, a, val, device):
    """NLL kiểm định (bit/ký tự) trên tập cửa sổ cố định."""
    model.eval()
    g = torch.Generator(device=device).manual_seed(1234)
    x, elig = val.batch(a.eval_windows, a.len, gen=g)
    n_tok = (elig.sum() if elig is not None else torch.tensor(x.numel())).item()
    if a.kind == "arm":
        tot = arm_nll(model, x, elig).sum().item()
    else:
        tot = mdm_nll(model, x, n_mc=a.eval_mc, eligible=elig, generator=g).sum().item()
    model.train()
    return tot / n_tok / LN2


def main():
    a = args()
    torch.manual_seed(a.seed)
    device = default_device()
    name = a.name or f"{a.task}_{a.kind}_{a.size}"
    lr = a.lr or LR[a.size]
    if a.task == "wiki":
        train, val = WikiData(device, "train"), WikiData(device, "val")
    else:
        train = val = KieuData(device, a.len, a.task)
    model = build(a.kind, a.size, max_len=max(a.len + 1, 256)).to(device)
    N = model.n_params()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=a.wd)
    ck_path, log_path = ROOT / "ckpt" / f"{name}.pt", ROOT / "results" / "logs" / f"{name}.json"
    ck_path.parent.mkdir(exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log, step0 = [], 0
    if a.resume and ck_path.exists():
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step0, log = ck["step"], ck["log"]
        print(f"tiếp tục từ bước {step0}")
    print(f"{name}: {a.kind} cỡ {a.size}, {N/1e6:.2f} triệu tham số (không tính nhúng), thiết bị {device}")

    def save(step):
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, log=log,
                        config=model.config, args=vars(a), n_params=N), ck_path)
        log_path.write_text(json.dumps(dict(name=name, args=vars(a), n_params=N, log=log), indent=1))

    amp = torch.autocast(device_type=device if device != "mps" else "mps", dtype=torch.bfloat16,
                         enabled=a.amp == "bf16" and device != "cpu")
    model.train()
    t0, run = time.time(), 0.0
    for step in range(step0, a.steps):
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, a, lr)
        x, elig = train.batch(a.batch, a.len)
        with amp:
            loss = mdm_loss(model, x, elig) if a.kind == "mdm" else arm_loss(model, x, elig)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run = 0.98 * run + 0.02 * loss.item() if step > step0 else loss.item()
        done = step + 1
        if done % a.eval_every == 0 or done == a.steps:
            v = evaluate(model, a, val, device)
            tokens = done * a.batch * a.len
            log.append(dict(step=done, tokens=tokens, flops=6 * N * tokens, train_bits=run / LN2,
                            val_bits=v, sec=round(time.time() - t0, 1)))
            print(f"bước {done:6d}  train {run / LN2:.3f}  val {v:.3f} bit/ký tự  {time.time() - t0:.0f}s", flush=True)
            save(done)
    save(a.steps)


if __name__ == "__main__":
    main()
