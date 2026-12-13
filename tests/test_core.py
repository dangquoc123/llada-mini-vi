"""Kiểm tra lõi bằng số. Chạy: python tests/test_core.py"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lladamini.arm import arm_generate, arm_nll  # noqa: E402
from lladamini.mdm import _split_counts, forward_process, mdm_generate, mdm_loss, mdm_nll  # noqa: E402
from lladamini.model import build  # noqa: E402
from lladamini.vocab import MASK, N_CHARS, PAD, SEP, V_OUT, decode, encode  # noqa: E402

ok = 0


def check(cond, msg):
    global ok
    assert cond, msg
    ok += 1
    print("  ✓", msg)


class Uniform(nn.Module):
    """Mô hình dự đoán đều trên V_OUT ký hiệu: −log p(x) = L·log V_OUT chính xác."""
    def forward(self, x):
        return torch.zeros(*x.shape, V_OUT)


class Oracle(nn.Module):
    """Biết đáp án: logits rất lớn ở ký hiệu đúng."""
    def __init__(self, x0):
        super().__init__()
        self.x0 = x0

    def forward(self, x):
        tgt = self.x0.repeat_interleave(x.shape[0] // self.x0.shape[0], 0)
        return 30.0 * torch.nn.functional.one_hot(tgt, V_OUT).float()


torch.manual_seed(0)
print("bảng ký hiệu")
s = "trăm năm trong cõi người ta"
check(decode(encode(s)) == s, "mã hoá rồi giải mã giữ nguyên câu có dấu")
check(N_CHARS == 94 and MASK == V_OUT, "94 ký tự, MASK nằm ngoài tập đầu ra")

print("chiều thuận (1)")
x0 = torch.randint(0, N_CHARS, (4000, 64))
xt, m, p = forward_process(x0)
rate = m.float().mean(1)
check(abs(rate.mean().item() - 0.5) < 0.02, "tỉ lệ che trung bình ≈ E[t] = 0,5")
check(torch.corrcoef(torch.stack([rate, p[:, 0]]))[0, 1] > 0.95, "tỉ lệ che từng hàng bám theo t của hàng")
check(((xt == MASK) == m).all().item(), "ô che = [MASK], ô khác giữ nguyên")
elig = torch.zeros_like(x0, dtype=torch.bool)
elig[:, 32:] = True
_, m2, _ = forward_process(x0, elig)
check(not m2[:, :32].any().item(), "phần câu lệnh (không eligible) không bao giờ bị che")

print("mất mát (2) và cận NLL (3)")
x = torch.randint(0, N_CHARS, (8, 32))
u = Uniform()
lv = sum(mdm_loss(u, torch.randint(0, N_CHARS, (4000, 32))).item() for _ in range(5)) / 5
check(abs(lv - math.log(V_OUT)) < 0.05, f"E[(1/t)·#che·logV]/L ≈ log V với mô hình đều (mất mát không chệch) ({lv:.3f} vs {math.log(V_OUT):.3f})")
nll = mdm_nll(u, x, n_mc=64)
check(torch.allclose(nll, torch.full_like(nll, 32 * math.log(V_OUT)), rtol=1e-5),
      "cận (3) với mô hình đều = L·log V chính xác (mọi mẫu MC đều bằng nhau)")
check(torch.allclose(arm_nll(u, x), torch.full((8,), 32 * math.log(V_OUT)), rtol=1e-5),
      "ARM với mô hình đều cũng ra L·log V")
check(mdm_nll(Oracle(x), x, n_mc=8).max().item() < 1e-6, "mô hình biết đáp án: cận ≈ 0")

print("lấy mẫu")
c = _split_counts(torch.tensor([10, 7, 0]), 4)
check(c.tolist() == [[3, 3, 2, 2], [2, 2, 2, 1], [0, 0, 0, 0]], "chia số ô mở cho các bước như LLaDA")
target = torch.randint(0, N_CHARS, (3, 40))
start = target.clone()
start[:, 10:] = MASK
for rm in ["low_confidence", "random"]:
    for bl in [None, 8]:
        out, nfe = mdm_generate(Oracle(target), start, steps=10, remasking=rm, block_len=bl)
        check((out == target).all().item() and nfe == 10, f"điền đúng hết với mô hình biết đáp án ({rm}, khối {bl}), NFE = 10")
torch.manual_seed(1)
net = build("mdm", "xs", 64).eval()
out, _ = mdm_generate(net, start, steps=5)
check((out[:, :10] == start[:, :10]).all().item() and not (out == MASK).any().item(),
      "mạng thật: giữ nguyên phần cho trước, không còn ô [MASK]")

print("mặt nạ chú ý")
arm = build("arm", "xs", 64).eval()
a1 = torch.randint(0, N_CHARS, (1, 20))
a2 = a1.clone()
a2[0, 15] = (a2[0, 15] + 1) % N_CHARS
with torch.no_grad():
    d_arm = (arm(a1) - arm(a2)).abs().amax(-1)[0]
    d_mdm = (net(a1) - net(a2)).abs().amax(-1)[0]
check(d_arm[:15].max().item() < 1e-5 and d_arm[15:].max().item() > 1e-4, "ARM: đổi ký tự 15 không ảnh hưởng ô 0..14")
check(d_mdm[:15].max().item() > 1e-4, "MDM: đổi ký tự 15 ảnh hưởng cả ô phía trước (hai chiều)")
check(abs(arm.n_params() - net.n_params()) == 0, "ARM và MDM cùng số tham số")
g, nfe = arm_generate(arm, a1[:, :5], 7)
check(g.shape == (1, 12) and nfe == 7, "ARM sinh đúng số ký tự")
print(f"\n{ok} phép kiểm đều đạt.")
