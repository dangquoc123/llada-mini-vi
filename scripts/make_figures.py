"""Vẽ figures/*.png và results/tables.md từ results/*.json."""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
C = {"mdm": "#2a78d6", "arm": "#eb6834"}           # màu theo mô hình, cố định ở mọi hình
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#2b2b2a", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})
tables = []


def e1():
    logs = sorted((RES / "logs").glob("wiki_*.json"))
    if not logs:
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    order = {"xs": 0, "s": 1, "m": 2, "l": 3}
    markers = ["o", "s", "^", "D"]
    for p in sorted(logs, key=lambda p: (json.loads(p.read_text())["args"]["kind"],
                                         order[json.loads(p.read_text())["args"]["size"]])):
        d = json.loads(p.read_text())
        k, s = d["args"]["kind"], d["args"]["size"]
        f = [r["flops"] for r in d["log"]]
        v = [r["val_bits"] for r in d["log"]]
        ax.plot(f, v, color=C[k], lw=2, marker=markers[order[s]], ms=5, mec="white", mew=1,
                label=f"{'MDM (LLaDA)' if k == 'mdm' else 'ARM'} – cỡ {s} ({d['n_params'] / 1e6:.1f}M)")
    ax.set_xscale("log")
    ax.set_xlabel("FLOPs huấn luyện (≈ 6·N·D)")
    ax.set_ylabel("NLL kiểm định (bit/ký tự)")
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(FIG / "e1_scaling.png", dpi=300)
    plt.close(fig)
    t = RES / "e1_test_nll.json"
    if t.exists():
        rows = json.loads(t.read_text())["rows"]
        md = ["| Mô hình | Cỡ | Tham số | FLOPs | NLL test (bit/ký tự) |", "|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: (order[r["size"]], r["kind"])):
            se = f" ± {r['mc_se']:.3f}" if r["kind"] == "mdm" else ""
            md.append(f"| {'MDM (LLaDA) ≤' if r['kind'] == 'mdm' else 'ARM'} | {r['size']} | "
                      f"{r['n_params'] / 1e6:.1f}M | {r['flops']:.2e} | {r['test_bits']:.3f}{se} |")
        tables.append("## E1 — NLL test\n\n" + "\n".join(md))


PAPER_T4 = {"LLaDA 8B Instruct": (51.8, 45.6), "GPT-4o": (82.7, 34.3), "Qwen2.5-7B Instruct": (75.9, 38.0)}


def _load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8"))["table"] if p.exists() else []


def _get(rows, model, direction, key="exact_match", pairs="test", mode=None):
    for r in rows:
        if r["model"] == model and r["direction"] == direction and r["pairs"] == pairs \
                and (mode is None or r.get("mode") == mode):
            return r[key]
    return None


def e2():
    inst, fill = _load("e2_reversal_kieu400.json"), _load("e2_infill_kieu400.json")
    if inst:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.5), gridspec_kw=dict(width_ratios=[2.2, 1]))
        groups = [("Câu lệnh\nxuôi", inst, "xuôi", None), ("Câu lệnh\nngược", inst, "ngược", None),
                  ("Điền chỗ trống\nxuôi", fill, "xuôi", "tự do"), ("Điền chỗ trống\nngược", fill, "ngược", "tự do")]
        w = 0.36
        for j, (m, lab) in enumerate([("MDM (LLaDA)", "MDM (LLaDA), 6,4M"), ("ARM", "ARM, 6,4M")]):
            for i, (_, rows, d, mode) in enumerate(groups):
                x = i + (j - 0.5) * (w + 0.03)
                v = _get(rows, m, d, mode=mode)
                if v is None:
                    ax.text(x, 2, "không\náp dụng", ha="center", va="bottom", fontsize=7.5, color=MUTED)
                    continue
                ax.bar(x, v, width=w, color=C["mdm" if j == 0 else "arm"], label=lab if i == 0 else None)
                ax.text(x, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(range(4), [g[0] for g in groups])
        ax.set_ylabel("Khớp nguyên câu (%)")
        ax.set_ylim(0, 128)
        ax.set_yticks(range(0, 101, 20))
        ax.set_title("Nhóm: Truyện Kiều (399 cặp test)", fontsize=10, color=INK)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper center", ncol=2, fontsize=8.5)
        for j, (m, col) in enumerate([("LLaDA 8B Instruct", C["mdm"]), ("GPT-4o", C["arm"])]):
            for i, v in enumerate(PAPER_T4[m]):
                x = i + (j - 0.5) * (w + 0.03)
                ax2.bar(x, v, width=w, color=col, label=m if i == 0 else None)
                ax2.text(x, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax2.set_xticks([0, 1], ["Câu lệnh\nxuôi", "Câu lệnh\nngược"])
        ax2.set_ylim(0, 128)
        ax2.set_yticks(range(0, 101, 20))
        ax2.set_title("Bài gốc: Bảng 4 (thơ Trung Quốc)", fontsize=10, color=INK)
        ax2.grid(axis="x", visible=False)
        ax2.legend(loc="upper center", ncol=2, fontsize=8.5, columnspacing=0.8, handlelength=1.2)
        fig.tight_layout()
        fig.savefig(FIG / "e2_reversal.png", dpi=300)
        plt.close(fig)
    md = ["| Thiết lập | Mô hình | Cách hỏi | Xuôi: khớp / ký tự (%) | Ngược: khớp / ký tự (%) |",
          "|---|---|---|---|---|"]

    def cell(rows, m, d, mode=None):
        em, ca = _get(rows, m, d, mode=mode), _get(rows, m, d, "char_acc", mode=mode)
        return "—" if em is None else f"{em} / {ca}"
    setups = [("Kiều-400, 20k bước MDM", inst, fill), ("Kiều đầy đủ, 20k bước MDM", _load("e2_reversal.json"),
                                                       _load("e2_infill_kieu.json")),
              ("Kiều đầy đủ, 4k bước MDM", _load("e2_reversal_4k.json"), [])]
    for name, ins, fil in setups:
        for m in ("MDM (LLaDA)", "ARM"):
            if ins and _get(ins, m, "xuôi") is not None:
                md.append(f"| {name} | {m} | câu lệnh | {cell(ins, m, 'xuôi')} | {cell(ins, m, 'ngược')} |")
            for mode in ("tự do", "biết độ dài"):
                if fil and _get(fil, m, "xuôi", mode=mode) is not None:
                    md.append(f"| {name} | {m} | điền chỗ trống ({mode}) | {cell(fil, m, 'xuôi', mode)} "
                              f"| {cell(fil, m, 'ngược', mode)} |")
    for m, (f, b) in PAPER_T4.items():
        md.append(f"| Bài gốc, Bảng 4 | {m} | câu lệnh | {f} | {b} |")
    tables.append("## E2 — Lời nguyền đảo ngược (cặp test; bài gốc đo độ chính xác trên 496 cặp thơ)\n\n"
                  + "\n".join(md))


def e3():
    p = RES / "e3_sampling.json"
    if not p.exists():
        return
    rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
    mdm = [r for r in rows if r["kind"] == "mdm"]
    ref = {r["kind"]: r for r in rows if r["kind"] in ("ref", "arm")}
    if not mdm:
        raise ValueError(f"No MDM sampling rows found in {p}")
    combos = [("low_confidence", 64, "độ tin thấp, 1 khối"), ("low_confidence", 16, "độ tin thấp, khối 16"),
              ("random", 64, "ngẫu nhiên, 1 khối"), ("random", 16, "ngẫu nhiên, khối 16")]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for ax, key, lab in [(axes[0], "judge_bits", "NLL dưới ARM lớn (bit/ký tự) ↓"),
                         (axes[1], "valid_syl", "Âm tiết hợp lệ (%) ↑")]:
        for (rm, bl, name), col in zip(combos, SERIES):
            pts = sorted((r["nfe"], r[key]) for r in mdm if r["remasking"] == rm and r["block"] == bl)
            if pts:
                ax.plot(*zip(*pts), color=col, lw=2, marker="o", ms=5, mec="white", mew=1, label=name)
        for k, ls, name in [("ref", ":", "văn bản thật"), ("arm", "--", "ARM tham lam")]:
            if k in ref:
                ax.hlines(ref[k][key], 7, 68, color=MUTED, ls=ls, lw=1.2)
                ax.text(70, ref[k][key], " " + name, color=MUTED, fontsize=8, va="center")
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
        ax.set_xlim(7, 160)
        ax.set_xlabel("Số lần gọi mạng (NFE)")
        ax.set_ylabel(lab)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "e3_sampling.png", dpi=300)
    plt.close(fig)
    md = ["| Cách sinh | NFE | NLL dưới ARM ↓ | Âm tiết hợp lệ % ↑ | distinct-2 % ↑ |", "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['method']} | {r['nfe']} | {r['judge_bits']} | {r['valid_syl']} | {r['distinct2']} |")
    tables.append("## E3 — Chiến lược lấy mẫu\n\n" + "\n".join(md))


def update_e3_table_only(section):
    path = RES / "tables.md"
    previous = path.read_text(encoding="utf-8") if path.exists() else ""
    retained = [
        part.strip()
        for part in re.split(r"(?m)(?=^## )", previous)
        if part.strip() and not part.lstrip().startswith("## E3 —")
    ]
    retained.append(section)
    path.write_text("\n\n".join(retained) + "\n", encoding="utf-8")


def e2_curves():
    """Đường học trên Truyện Kiều."""
    runs = [("kieu400_mdm_m", "mdm", "-", "MDM, Kiều-400"), ("kieu400_arm_m", "arm", "-", "ARM, Kiều-400"),
            ("kieu_mdm_m", "mdm", "--", "MDM, Kiều đầy đủ"), ("kieu_arm_m", "arm", "--", "ARM, Kiều đầy đủ")]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for name, k, ls, lab in runs:
        p = RES / "logs" / f"{name}.json"
        if not p.exists():
            continue
        log = json.loads(p.read_text())["log"]
        ax.plot([r["step"] for r in log], [r["val_bits"] for r in log], color=C[k], ls=ls, lw=2,
                marker="o", ms=3.5, mec="white", mew=0.8, label=lab)
    ax.set_xlabel("Bước huấn luyện")
    ax.set_ylabel("Mất mát trên dữ liệu thơ (bit/ký tự)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "e2_training.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vẽ hình và bảng từ kết quả thực nghiệm.")
    parser.add_argument("--e3-only", action="store_true",
                        help="chỉ cập nhật hình E3 và phần E3 trong bảng, giữ nguyên E1/E2")
    args = parser.parse_args()
    if args.e3_only:
        e3()
        if not tables:
            raise FileNotFoundError(f"Cannot build E3 figure/table; missing or invalid {RES / 'e3_sampling.json'}")
        update_e3_table_only(tables[0])
        print("hình →", FIG / "e3_sampling.png", "| bảng E3 →", RES / "tables.md")
        raise SystemExit(0)
    for f in (e1, e2, e2_curves, e3):
        try:
            f()
        except Exception as ex:  # bỏ qua hình chưa có kết quả
            print(f.__name__, "lỗi:", ex, file=sys.stderr)
    (RES / "tables.md").write_text("\n\n".join(tables) + "\n", encoding="utf-8")
    print("hình →", FIG, "| bảng →", RES / "tables.md")
