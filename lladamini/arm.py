"""ARM đối chứng: cùng mạng với MDM, chỉ thêm mặt nạ nhân quả."""
import torch
import torch.nn.functional as F

from .vocab import BOS


def shift_in(x):
    """Đầu vào ARM: [BOS] + x[:-1]; đích là x."""
    return torch.cat([torch.full_like(x[:, :1], BOS), x[:, :-1]], 1)


def arm_token_nll(model, x):
    logits = model(shift_in(x)).float()
    return F.cross_entropy(logits.transpose(1, 2), x, reduction="none")     # (B, L) nat


def arm_loss(model, x, eligible=None):
    nll = arm_token_nll(model, x)
    if eligible is None:
        return nll.mean()
    return ((nll * eligible).sum(1) / eligible.sum(1).clamp_min(1)).mean()


@torch.no_grad()
def arm_nll(model, x, eligible=None):
    """−log p(x) (nat) trên các ô eligible của từng chuỗi."""
    nll = arm_token_nll(model, x)
    if eligible is not None:
        nll = nll * eligible
    return nll.sum(1)


@torch.no_grad()
def arm_generate(model, prompt, n_new, temperature=0.0, max_len=None):
    """Sinh tham lam n_new ký tự sau prompt. Trả (chuỗi, nfe)."""
    x = prompt.clone()
    for _ in range(n_new):
        inp = torch.cat([torch.full_like(x[:, :1], BOS), x], 1)
        if max_len is not None:
            inp = inp[:, -max_len:]
        logits = model(inp)[:, -1].float()
        if temperature > 0:
            nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1)
        else:
            nxt = logits.argmax(-1, keepdim=True)
        x = torch.cat([x, nxt], 1)
    return x, n_new
