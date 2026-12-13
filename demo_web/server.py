"""Máy chủ demo E2: mở từng ô [MASK] của MDM trên Truyện Kiều (Kiều-400).

    python demo_web/server.py --port 8765

API: GET /api/poem, POST /api/fill (chọn cặp câu có sẵn), POST /api/guess (gõ câu bất kỳ).
"""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from exp_infill import FREE, build, cut  # noqa: E402
from exp_reversal import ARM_NEW, ask  # noqa: E402
from lladamini.arm import arm_generate  # noqa: E402
from lladamini.data import KieuData  # noqa: E402
from lladamini.model import default_device, load  # noqa: E402
from lladamini.vocab import MASK, SEP, clean, decode, encode  # noqa: E402

PAGE = Path(__file__).with_name("index.html")
DATA = "kieu400"
L = 96
MAX_CHARS = 48          # câu thơ dài nhất mô hình từng thấy
JSON = "application/json; charset=utf-8"

dev = default_device()
data = KieuData(dev, L, DATA)
mdm, _ = load(str(ROOT / f"ckpt/{DATA}_mdm_m.pt"), dev)
arm, _ = load(str(ROOT / f"ckpt/{DATA}_arm_m.pt"), dev)
TRAIN, TEST = set(data.train_pairs), set(data.test_pairs)


def sym(t):
    """Ký hiệu hiển thị cho một token (dấu ngăn câu vẽ là '/' cho dễ đọc)."""
    return "/" if t == SEP else decode([t])


@torch.no_grad()
def trace_fill(x, lo, n, remask, seed):
    """Mở lần lượt n ô [MASK]; trả về nhật ký [vị trí trong vùng trống, ký tự, độ tin]."""
    torch.manual_seed(seed)
    steps = []
    for _ in range(n):
        conf, pred = F.softmax(mdm(x).float()[0], -1).max(-1)
        rank = conf if remask == "low_confidence" else torch.rand_like(conf)
        rank = torch.where(x[0] == MASK, rank, torch.full_like(rank, -1.0))   # chỉ chọn ô còn trống
        k = int(rank.argmax())
        x[0, k] = pred[k]
        steps.append([k - lo, sym(int(pred[k])), round(float(conf[k]), 3)])
    return steps


@torch.no_grad()
def arm_answer(given):
    """Câu ARM sinh tiếp sau câu đã cho (ARM không trả lời được hướng ngược)."""
    t = encode(given) + [SEP]
    out, _ = arm_generate(arm, torch.tensor([t], device=dev), ARM_NEW)
    return cut(out[0, len(t):].tolist(), "next", True)


def run(given, gold, direction, n, remask, seed):
    """Điền n ô trống cạnh câu `given`, kèm đối chiếu ARM và cách hỏi bằng câu lệnh."""
    row, lo = build(direction, given, n)
    x = torch.tensor([row], device=dev)
    steps = trace_fill(x, lo, n, remask, seed)
    got = cut(x[0, lo:lo + n].tolist(), direction, n == FREE)
    return dict(n=n, given=given, gold=gold, answer=got, ok=gold is not None and got == gold,
                steps=steps, direction=direction,
                arm=arm_answer(given) if direction == "next" else None,
                inst_mdm=ask("mdm", mdm, [(direction, given)], L, dev)[0],
                inst_arm=ask("arm", arm, [(direction, given)], L, dev)[0])


def fill(i, direction, free, remask, seed):
    """Cặp câu thứ i trong bài: che câu trên hoặc câu dưới rồi để MDM điền."""
    lines = data.lines
    given, gold = (lines[i + 1], lines[i]) if direction == "prev" else (lines[i], lines[i + 1])
    return run(given, gold, direction, FREE if free else len(encode(gold)), remask, seed)


def guess(text, direction, remask, seed):
    """Câu người dùng gõ: tìm xem có trong bài không rồi hỏi MDM ở chế độ tự do."""
    given = clean(text)
    if not given:
        return dict(error="Gõ một câu trước đã.")
    if len(given) > MAX_CHARS:
        return dict(error=f"Câu dài {len(given)} ký tự; mô hình học câu thơ, tối đa {MAX_CHARS}.")
    lines = data.lines
    j = lines.index(given) if given in lines else None
    pair = None if j is None else (j - 1 if direction == "prev" else j)
    gold = lines[pair if direction == "prev" else pair + 1] if pair is not None and 0 <= pair < len(lines) - 1 else None
    out = run(given, gold, direction, FREE, remask, seed)
    out["line"] = None if j is None else j + 1
    out["pair_set"] = None if gold is None else ("train" if pair in TRAIN else "test" if pair in TEST else None)
    return out


def _huong(q):
    return "next" if q.get("dir") == "next" else "prev"


def _remask(q):
    return "random" if q.get("remask") == "random" else "low_confidence"


class H(BaseHTTPRequestHandler):
    def _send(self, body, ctype=JSON, code=200):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _json(self, obj, code=200):
        self._send(json.dumps(obj, ensure_ascii=False), code=code)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/poem":
            return self._json(dict(lines=data.lines, test=data.test_pairs, train=data.train_pairs))
        self._send("{}", code=404)

    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        if self.path == "/api/guess":
            r = guess(str(q.get("text", ""))[:200], _huong(q), _remask(q), int(q.get("seed", 0)))
            return self._json(r, code=400 if "error" in r else 200)
        if self.path != "/api/fill":
            return self._send("{}", code=404)
        i = int(q.get("i", 0))
        if not 0 <= i < len(data.lines) - 1:
            return self._send('{"error":"chỉ số ngoài phạm vi"}', code=400)
        self._json(fill(i, _huong(q), bool(q.get("free", True)), _remask(q), int(q.get("seed", 0))))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    print(f"http://localhost:{a.port}")
    HTTPServer(("127.0.0.1", a.port), H).serve_forever()
