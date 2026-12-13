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
from exp_infill import cut  # noqa: E402
from exp_reversal import ask  # noqa: E402
from lladamini.arm import arm_generate  # noqa: E402
from lladamini.data import KieuData  # noqa: E402
from lladamini.model import default_device, load  # noqa: E402
from lladamini.vocab import MASK, SEP, clean, decode, encode  # noqa: E402

PAGE = Path(__file__).with_name("index.html")
dev = default_device()
data = KieuData(dev, 96, "kieu400")
mdm, _ = load(str(ROOT / "ckpt/kieu400_mdm_m.pt"), dev)
arm, _ = load(str(ROOT / "ckpt/kieu400_arm_m.pt"), dev)


def sym(t):
    if t == SEP:
        return "/"
    return decode([t])


@torch.no_grad()
def run(given, gold, direction, n, remask, seed):
    g = encode(given)
    if direction == "prev":
        x, lo = [MASK] * n + [SEP] + g + [SEP], 0
    else:
        x, lo = g + [SEP] + [MASK] * n + [SEP], len(g) + 1
    x = torch.tensor([x], device=dev)
    torch.manual_seed(seed)
    steps = []
    for _ in range(n):
        conf, pred = F.softmax(mdm(x).float()[0], -1).max(-1)
        score = conf if remask == "low_confidence" else torch.rand_like(conf)
        score = torch.where(x[0] == MASK, score, torch.full_like(score, -1.0))
        k = int(score.argmax())
        x[0, k] = pred[k]
        steps.append([k - lo, sym(int(pred[k])), round(float(conf[k]), 3)])
    got = cut(x[0, lo:lo + n].tolist(), direction, n == 40)
    out = dict(n=n, given=given, gold=gold, answer=got, ok=gold is not None and got == gold,
               steps=steps, direction=direction)
    if direction == "next":
        t = g + [SEP]
        a, _ = arm_generate(arm, torch.tensor([t], device=dev), 48)
        out["arm"] = cut(a[0, len(t):].tolist(), "next", True)
    else:
        out["arm"] = None
    out["inst_mdm"] = ask("mdm", mdm, [(direction, given)], 96, dev)[0]
    out["inst_arm"] = ask("arm", arm, [(direction, given)], 96, dev)[0]
    return out


def fill(i, direction, free, remask, seed):
    lines = data.lines
    given, gold = (lines[i + 1], lines[i]) if direction == "prev" else (lines[i], lines[i + 1])
    return run(given, gold, direction, 40 if free else len(encode(gold)), remask, seed)


TRAIN, TEST = set(data.train_pairs), set(data.test_pairs)


def guess(text, direction, remask, seed):
    given = clean(text)
    if not given:
        return dict(error="Gõ một câu trước đã.")
    if len(given) > 48:
        return dict(error=f"Câu dài {len(given)} ký tự; mô hình học câu thơ, tối đa 48.")
    lines = data.lines
    j = lines.index(given) if given in lines else None
    pair = None if j is None else (j - 1 if direction == "prev" else j)
    gold = lines[pair if direction == "prev" else pair + 1] if pair is not None and 0 <= pair < len(lines) - 1 else None
    out = run(given, gold, direction, 40, remask, seed)
    out["line"] = None if j is None else j + 1
    out["pair_set"] = None if gold is None else ("train" if pair in TRAIN else "test" if pair in TEST else None)
    return out


class H(BaseHTTPRequestHandler):
    def _send(self, body, ctype="application/json; charset=utf-8", code=200):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/poem":
            return self._send(json.dumps(dict(lines=data.lines, test=data.test_pairs, train=data.train_pairs),
                                         ensure_ascii=False))
        self._send("{}", code=404)

    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        if self.path == "/api/guess":
            r = guess(str(q.get("text", ""))[:200], "next" if q.get("dir") == "next" else "prev",
                      "random" if q.get("remask") == "random" else "low_confidence", int(q.get("seed", 0)))
            return self._send(json.dumps(r, ensure_ascii=False), code=400 if "error" in r else 200)
        if self.path != "/api/fill":
            return self._send("{}", code=404)
        i = int(q.get("i", 0))
        if not 0 <= i < len(data.lines) - 1:
            return self._send('{"error":"chỉ số ngoài phạm vi"}', code=400)
        r = fill(i, "prev" if q.get("dir") == "prev" else "next", bool(q.get("free", True)),
                 "random" if q.get("remask") == "random" else "low_confidence", int(q.get("seed", 0)))
        self._send(json.dumps(r, ensure_ascii=False))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    print(f"http://localhost:{a.port}")
    HTTPServer(("127.0.0.1", a.port), H).serve_forever()
