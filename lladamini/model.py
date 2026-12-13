"""Transformer kiểu LLaMA (RMSNorm, SwiGLU, RoPE) dùng chung cho MDM và ARM.

ARM: causal=True. MDM: causal=False. Mạng không nhận t.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocab import V_IN, V_OUT

# Các cỡ cho E1, tham số ~ 12·n_layer·d² chưa tính nhúng
SIZES = {
    "xs": dict(d=128, n_layer=4, n_head=4),    # ~0,8 triệu
    "s": dict(d=192, n_layer=6, n_head=6),     # ~2,7 triệu
    "m": dict(d=256, n_layer=8, n_head=8),     # ~6,3 triệu
    "l": dict(d=384, n_layer=10, n_head=6),    # ~17,7 triệu
}


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.w


def rope_table(L, hd, device="cpu", base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device).float() / hd))
    ang = torch.arange(L, device=device).float()[:, None] * inv[None]
    return ang.cos(), ang.sin()


def rotate(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, n_head, causal):
        super().__init__()
        self.n_head, self.causal = n_head, causal
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        h = int(8 * d / 3 / 64 + 0.999) * 64 if d >= 192 else 4 * d   # SwiGLU ẩn ~ 8d/3
        self.w1 = nn.Linear(d, h, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)

    def forward(self, x, cos, sin):
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.n_head, d // self.n_head).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos[:L], sin[:L]), rotate(k, cos[:L], sin[:L])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.o(y.transpose(1, 2).reshape(B, L, d))
        z = self.n2(x)
        return x + self.w2(F.silu(self.w1(z)) * self.w3(z))


class Transformer(nn.Module):
    def __init__(self, d=256, n_layer=8, n_head=8, max_len=256, causal=False):
        super().__init__()
        self.config = dict(d=d, n_layer=n_layer, n_head=n_head, max_len=max_len, causal=causal)
        self.emb = nn.Embedding(V_IN, d)
        self.blocks = nn.ModuleList([Block(d, n_head, causal) for _ in range(n_layer)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, V_OUT, bias=False)
        cos, sin = rope_table(max_len, d // n_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for b in self.blocks:   # khởi tạo nhỏ cho nhánh dư (như GPT-2)
            nn.init.normal_(b.o.weight, std=0.02 / (2 * n_layer) ** 0.5)
            nn.init.normal_(b.w2.weight, std=0.02 / (2 * n_layer) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h, self.cos, self.sin)
        return self.head(self.norm(h))

    def n_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.emb.weight.numel() + self.head.weight.numel()
        return n


def build(kind: str, size: str, max_len: int = 256) -> Transformer:
    assert kind in ("mdm", "arm")
    return Transformer(**SIZES[size], max_len=max_len, causal=(kind == "arm"))


def default_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load(path, device=None):
    device = device or default_device()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Transformer(**ck["config"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck
