"""Vẽ confusion matrix của mô hình CBM đề xuất từ kết quả đã lưu trong results/."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import seaborn as sns
from seaborn.utils import relative_luminance

ROOT_DIR = Path(__file__).resolve().parent.parent
CLASS_NAMES = ["neu", "ang", "sad", "hap"]

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

# ─── Đọc kết quả của train_eval_loso.py (không gõ số bằng tay) ───
with open(ROOT_DIR / "results" / "loso_comparison_results.json", encoding="utf-8") as f:
    result = json.load(f)["models"]["Proposed_11_Optimal_CBM"]
cm = np.array(result["confusion_matrix"])
row_pct = cm / cm.sum(axis=1, keepdims=True) * 100
labels = np.array([[f"{n}\n{p:.1f}%" for n, p in zip(ns, ps)] for ns, ps in zip(cm, row_pct)])

# ─── Vẽ heatmap: màu theo tỷ lệ trong từng lớp thật, vì số mẫu các lớp khác nhau ───
fig, ax = plt.subplots(figsize=(7.5, 6))
sns.heatmap(
    row_pct,
    annot=labels,         # số câu và tỷ lệ trong lớp thật
    fmt="",
    cmap=LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#84b9f3", "#257de0", "#0e3d7e"]),
    vmin=0,
    vmax=100,
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
    cbar_kws={"label": "Tỷ lệ trong lớp thật (%)"},
    linewidths=2,
    linecolor="white",
    annot_kws={"fontsize": 12},
    ax=ax,
)

# Chọn chữ đen hoặc trắng theo độ tương phản với màu nền của từng ô
for text, color in zip(ax.texts, ax.collections[0].get_facecolors()):
    text.set_color("white" if relative_luminance(color) < 0.18 else "#191919")

ax.set_xlabel("Dự đoán (Predicted)", fontsize=12)
ax.set_ylabel("Thật (Actual)", fontsize=12)
ax.set_title(
    f"Confusion matrix: CBM 11 concepts, 5-fold LOSO\n"
    f"WA {result['WA (%)']:.2f}%, UA {result['UA (%)']:.2f}%",
    loc="left", fontsize=13, fontweight="bold", pad=12,
)
ax.tick_params(length=0)
plt.setp(ax.get_yticklabels(), rotation=0)

fig.tight_layout()
out_path = ROOT_DIR / "confusion_matrix.png"
fig.savefig(out_path, dpi=200)
print(f"Saved: {out_path}")
plt.show()
