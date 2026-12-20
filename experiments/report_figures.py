"""
Vẽ các hình của chương Pipeline 2 trong báo cáo LaTeX từ results/report/numbers.json.

  python experiments/report_figures.py <thư mục Images của báo cáo>
"""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
ROOT_DIR = Path(__file__).resolve().parent.parent
OUT =Path(sys.argv[1])
N = json.loads((ROOT_DIR / "results" / "report" / "numbers.json").read_text(encoding="utf-8"))

# Cùng bảng màu và phông chữ với các hình của Pipeline 1
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "pdf.fonttype": 42, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})
EMO = {"neu": "trung tính", "ang": "giận", "sad": "buồn", "hap": "vui"}
VI = {
    "Valence": "valence", "Arousal": "arousal", "Dominance": "dominance", "Energy_Mean": "độ to",
    "Energy_Variance": "biến thiên độ to", "Spectral_Centroid": "độ sáng giọng", "Pitch_Mean": "cao độ",
    "Pitch_Variance": "biến thiên cao độ", "Pause_Ratio": "tỉ lệ khoảng lặng", "HNR": "độ trong của giọng",
    "Spectral_Slope_Low": "độ dốc phổ thấp",
}


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---------------------------------------------------------------- kiến trúc
fig, ax = plt.subplots(figsize=(7.3, 3.05))
ax.set_xlim(0, 100), ax.set_ylim(0, 42), ax.axis("off")
GRAY_F, BLUE_F, GOLD_F, GOLD = "#f0efec", "#e1edfa", "#fdf1d7", "#b87f00"


def box(x, yb, w, h, text, face, edge, bold=False):
    ax.add_patch(FancyBboxPatch((x, yb), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=face, ec=edge, lw=1.2))
    ax.text(x + w / 2, yb + h / 2, text, ha="center", va="center", fontsize=7.6, linespacing=1.3,
            weight="bold" if bold else "normal")


def arrow(a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=MUTED, lw=1.2, shrinkA=0, shrinkB=0))


box(0, 16, 12, 10, "Âm thanh\n16 kHz,\nmono", GRAY_F, MUTED)
box(15.5, 12, 17, 18, "WavLM-large\n(đóng băng)\n\ntrung bình\ntầng 12–24 và\ntheo thời gian:\n1 024 chiều", GRAY_F, MUTED)
for yb, label in ((29.5, "Nhánh ngữ điệu\n5 khái niệm"), (16, "Nhánh chất giọng\n3 khái niệm"), (2.5, "Nhánh cảm nhận\n3 khái niệm")):
    box(37, yb, 16, 10, label, BLUE_F, BLUE)
    arrow((32.5, 21), (37, yb + 5))
    arrow((53, yb + 5), (58, 21 + (yb - 16) * 0.75))
box(58, 5, 16, 32, "11 khái niệm\n(nút cổ chai)\n\n8 âm học\n3 cảm nhận:\nvalence, arousal,\ndominance", GOLD_F, GOLD)
box(78, 14.5, 10, 13, "Bộ phân\nloại $f$\ntuyến tính\n11 × 4", BLUE_F, BLUE)
box(91.5, 26, 8.5, 9, "Cảm\nxúc", "white", INK, True)
box(91.5, 7, 8.5, 9, "Lời giải\nthích", "white", INK, True)
arrow((12, 21), (15.5, 21)), arrow((74, 21), (78, 21))
arrow((88, 23), (91.5, 29)), arrow((88, 19), (91.5, 13))
save(fig, "p2_kien_truc.pdf")

# ---------------------------------------------------------------- ma trận nhầm lẫn
seq = LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#104281"])
fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.75))
names = list(EMO.values())
for ax, key, title in zip(axes, ("confusion_cbm11", "confusion_blackbox"), ("CBM (Pipeline 2)", "Hộp đen")):
    M = np.array(N[key])
    ax.imshow(M, cmap=seq, vmin=0, vmax=0.85, aspect="auto")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="white" if M[i, j] > 0.5 else INK)
    ax.set_xticks(range(4), names), ax.set_yticks(range(4), names)
    ax.set_xlabel("dự đoán"), ax.set_title(title)
    ax.spines[:].set_visible(False)
axes[0].set_ylabel("nhãn đúng")
fig.tight_layout(w_pad=2.5)
save(fig, "p2_nham_lan.pdf")

# ---------------------------------------------------------------- trọng số
cols = ["Valence", "Arousal", "Dominance", "Energy_Mean", "Energy_Variance", "Spectral_Centroid", "Pitch_Mean",
        "Pitch_Variance", "Pause_Ratio", "HNR", "Spectral_Slope_Low"]
W = np.array([[N["weights"][e][c] for c in cols] for e in EMO])
div = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#9ec5f4", "#f0efec", "#f4b5b4", "#d63b3b"])
fig, ax = plt.subplots(figsize=(7.3, 2.6))
lim = np.abs(W).max()
ax.pcolormesh(W, cmap=div, norm=TwoSlopeNorm(0, -lim, lim), edgecolor="white", linewidth=1.5)
for i in range(4):
    for j in range(len(cols)):
        ax.text(j + 0.5, i + 0.5, f"{W[i, j]:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=8,
                color="white" if abs(W[i, j]) > 0.85 * lim else INK)
ax.axvline(3, color=MUTED, ls=":", lw=1.2)
ax.set_ylim(4, 0)
ax.set_yticks(np.arange(4) + 0.5, names)
ax.set_xticks(np.arange(len(cols)) + 0.5, [VI[c] for c in cols], rotation=38, ha="right", rotation_mode="anchor")
save(fig, "p2_trong_so.pdf")

# ---------------------------------------------------------------- bỏ dần khái niệm
E = N["explanations"]
steps = np.arange(12)
style = {"top": ("thứ tự của lời giải thích", BLUE, "-", "o"), "rand": ("ngẫu nhiên", MUTED, "--", "s"),
         "rev": ("thứ tự ngược", ORANGE, ":", "^")}
fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.6))
for k, (label, color, ls, mk) in style.items():
    axes[0].plot(steps, [E["p0"]] + E[f"prob_{k}"], color=color, ls=ls, marker=mk, ms=4, lw=1.8, label=label)
    axes[1].plot(steps, np.array([0] + E[f"flip_{k}"]) * 100, color=color, ls=ls, marker=mk, ms=4, lw=1.8)
axes[0].set_title("(a) Xác suất của lớp được dự đoán"), axes[1].set_title("(b) Dự đoán bị đổi (%)")
axes[0].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.set_xlabel("số khái niệm đã bỏ"), ax.grid(color=GRID, lw=0.7), ax.set_axisbelow(True)
    ax.set_xticks(range(0, 12, 2)), ax.set_ylim(0)
fig.tight_layout(w_pad=2)
save(fig, "p2_trung_thuc.pdf")

# ---------------------------------------------------------------- sửa khái niệm
single = sorted(((v["points"], VI[k]) for k, v in N["intervention"]["single"].items()))
fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.9), gridspec_kw={"width_ratios": [1, 1]})
ax = axes[0]
vals = np.array([s[0] for s in single])
ax.barh([s[1] for s in single], vals, color=[BLUE if v >= 0 else ORANGE for v in vals], height=0.62)
for i, v in enumerate(vals):
    ax.text(max(v, 0) + 0.12, i, "0.0" if abs(v) < 0.05 else f"{v:+.1f}".replace("-", "−"), va="center", fontsize=8)
ax.axvline(0, color=MUTED, lw=1)
ax.set_xlim(min(vals.min() - 0.4, -0.5), vals.max() + 1)
ax.set_xlabel("thay đổi UA (điểm)"), ax.set_title("(a) Sửa một khái niệm ở mọi câu")
ax.grid(axis="x", color=GRID, lw=0.7), ax.set_axisbelow(True), ax.tick_params(axis="y", length=0)
ax = axes[1]
cum = N["intervention"]["cumulative"]
delta = [(c["UA"] - cum[0]["UA"]) * 100 for c in cum]
ax.plot(range(len(cum)), delta, color=BLUE, marker="o", ms=4, lw=1.8)
for i, (text, dx, dy) in {1: ("+ valence", 0.35, 0.1), 2: ("+ dominance", 0.3, 0.25), 3: ("+ arousal", -0.3, -0.75)}.items():
    ax.text(i + dx, delta[i] + dy, text, fontsize=8, color=INK)
ax.set_xticks(range(0, 12, 2)), ax.set_ylim(0, max(delta) + 1)
ax.set_xlabel("số khái niệm được sửa, theo thứ tự cố định"), ax.set_ylabel("thay đổi UA (điểm)")
ax.set_title("(b) Sửa cộng dồn"), ax.grid(color=GRID, lw=0.7), ax.set_axisbelow(True)
fig.tight_layout(w_pad=2)
save(fig, "p2_can_thiep.pdf")
print("Đã vẽ 5 hình vào", OUT)
