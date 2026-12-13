"""MDM theo LLaDA: mất mát, cận NLL, lấy mẫu.

(1) che từng ký tự với xác suất t ~ U[0, 1]
(2) mất mát (1/t)·CE trên các ô bị che
(3) cận NLL ít phương sai: che đúng l ô rồi nhân L/l
"""
import math

import torch
import torch.nn.functional as F

from .vocab import MASK

LN2 = math.log(2.0)


def forward_process(x0, eligible=None, eps=1e-3):
    """(1). eligible: ô được phép che, None là mọi ô."""
    B, L = x0.shape
    t = torch.rand(B, device=x0.device)
    p_mask = ((1 - eps) * t + eps)[:, None].expand(B, L)
    masked = torch.rand(B, L, device=x0.device) < p_mask
    if eligible is not None:
        masked &= eligible
    return torch.where(masked, torch.full_like(x0, MASK), x0), masked, p_mask


def mdm_loss(model, x0, eligible=None, eps=1e-3):
    """(2), chia cho số ô được phép che của từng hàng. Đơn vị nat/ký tự."""
    xt, masked, p_mask = forward_process(x0, eligible, eps)
    logits = model(xt).float()
    ce = F.cross_entropy(logits.transpose(1, 2), x0, reduction="none")          # (B, L)
    tok = torch.where(masked, ce / p_mask, torch.zeros_like(ce))
    n = eligible.sum(1).clamp_min(1) if eligible is not None else torch.full((x0.shape[0],), x0.shape[1], device=x0.device)
    return (tok.sum(1) / n).mean()


@torch.no_grad()
def mdm_nll(model, x0, n_mc=32, chunk=256, eligible=None, generator=None):
    """(3). Cận trên của −log p(x0) (nat) từng chuỗi, trung bình n_mc mẫu. Ô ngoài eligible luôn hiện."""
    B, L = x0.shape
    elig = eligible if eligible is not None else torch.ones_like(x0, dtype=torch.bool)
    n_el = elig.sum(1)                                                           # (B,)
    xs = x0.repeat_interleave(n_mc, 0)
    el = elig.repeat_interleave(n_mc, 0)
    ne = n_el.repeat_interleave(n_mc, 0)
    out = torch.zeros(xs.shape[0], device=x0.device)
    for a in range(0, xs.shape[0], chunk):
        x, e, n = xs[a:a + chunk], el[a:a + chunk], ne[a:a + chunk]
        b = x.shape[0]
        # l ~ U{1..n}, che l ô có khoá ngẫu nhiên nhỏ nhất
        l = (torch.rand(b, device=x.device, generator=generator) * n).floor().long() + 1
        key = torch.rand(b, L, device=x.device, generator=generator)
        key = torch.where(e, key, torch.full_like(key, 2.0))
        rank = key.argsort(1).argsort(1)
        masked = rank < l[:, None]
        xt = torch.where(masked, torch.full_like(x, MASK), x)
        ce = F.cross_entropy(model(xt).float().transpose(1, 2), x, reduction="none")
        out[a:a + chunk] = (n / l) * torch.where(masked, ce, torch.zeros_like(ce)).sum(1)
    return out.view(B, n_mc).mean(1)


def _split_counts(total: torch.Tensor, steps: int):
    """Chia đều số ô cần mở cho các bước, như get_num_transfer_tokens của LLaDA."""
    base = total // steps
    rem = total % steps
    c = base[:, None].repeat(1, steps)
    c += (torch.arange(steps, device=total.device)[None] < rem[:, None]).long()
    return c


@torch.no_grad()
def mdm_generate(model, x, steps, remasking="low_confidence", block_len=None, temperature=0.0,
                 stop_after=None):
    """Điền mọi ô [MASK] trong x. Trả (x, nfe).

    remasking: 'low_confidence' | 'random'. block_len: None hoặc k (bán tự hồi quy, khối k ô).
    steps là tổng số bước của mọi khối.
    """
    x = x.clone()
    B, L = x.shape
    masked0 = x == MASK
    first = int(masked0.float().argmax(1).min()) if masked0.any() else L
    if block_len is None:
        bounds = [(first, L)]
    else:
        bounds = [(s, min(s + block_len, L)) for s in range(first, L, block_len)]
    n_blocks = len(bounds)
    per_block = [steps // n_blocks + (1 if i < steps % n_blocks else 0) for i in range(n_blocks)]
    pos = torch.arange(L, device=x.device)[None]
    nfe = 0
    for (s, e), k_steps in zip(bounds, per_block):
        in_block = (pos >= s) & (pos < e)
        k_steps = max(k_steps, 1)
        counts = _split_counts(((x == MASK) & in_block).sum(1), k_steps)
        for i in range(k_steps):
            mask_now = x == MASK
            if not (mask_now & in_block).any():
                break
            logits = model(x).float()
            nfe += 1
            if temperature > 0:
                g = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-20)))
                pred = (logits / temperature + g).argmax(-1)
            else:
                pred = logits.argmax(-1)
            if remasking == "low_confidence":
                conf = F.softmax(logits, -1).gather(-1, pred[..., None]).squeeze(-1)
            elif remasking == "random":
                conf = torch.rand(B, L, device=x.device)
            else:
                raise ValueError(remasking)
            conf = torch.where(mask_now & in_block, conf, torch.full_like(conf, -math.inf))
            k = counts[:, i]
            order = conf.argsort(1, descending=True)
            take = torch.zeros_like(mask_now)
            take.scatter_(1, order, torch.arange(L, device=x.device)[None].expand(B, L) < k[:, None])
            x = torch.where(take, pred, x)
    return x, nfe
