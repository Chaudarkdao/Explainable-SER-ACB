"""
Giai đoạn 5: Phân tích Khả năng Giải thích (Global Explainability)
và Thử nghiệm Can thiệp Khái niệm (Test-time Concept Intervention) cho mô hình CBM 11 Concepts.
"""

import argparse
import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns
from seaborn.utils import relative_luminance
from sklearn.metrics import accuracy_score, recall_score
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data_processing.extract_concepts_batch import ACOUSTIC_CONCEPT_NAMES, ALL_16_CONCEPT_NAMES

EMOTION_NAMES = ["Neutral (neu)", "Angry (ang)", "Sad (sad)", "Happy (hap)"]
NUM_FOLDS = 5

INK, QUIET, GRID = "#191919", "#666666", "#e7e7e7"
COLOR_WA, COLOR_UA = "#257de0", "#f47230"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#257de0", "#efefef", "#ec4647"])

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "text.color": INK,
    "axes.labelcolor": QUIET,
    "xtick.color": INK,
    "ytick.color": INK,
})


def load_fold_classifiers(checkpoints_dir: Path):
    """Đọc trọng số và bias của lớp phân loại cảm xúc từ checkpoint của từng fold."""
    weights, biases = [], []
    for fold in range(1, NUM_FOLDS + 1):
        path = checkpoints_dir / f"proposed_cbm16_fold{fold}.pt"
        state = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
        weights.append(state["emotion_classifier.weight"].numpy())
        biases.append(state["emotion_classifier.bias"].numpy())
    return np.stack(weights), np.stack(biases)


def predict_per_fold(concepts, weights, biases, fold_ids):
    """Dự đoán mỗi câu bằng đúng mô hình KHÔNG được huấn luyện trên session của câu đó."""
    logits = np.einsum("nk,nck->nc", concepts, weights[fold_ids]) + biases[fold_ids]
    return np.argmax(logits, axis=1)


def plot_global_weight_heatmap(weights: np.ndarray, output_path: Path):
    """
    Vẽ Heatmap ma trận trọng số W (4 cảm xúc x 11 concepts) của tầng phân loại cảm xúc,
    trung bình trên 5 fold. Giúp giải thích toàn cục quy luật âm học + VAD mà mô hình đã học.
    """
    limit = np.abs(weights).max()
    fig, ax = plt.subplots(figsize=(13, 4.8))
    sns.heatmap(
        weights,
        annot=True,
        fmt="+.2f",
        cmap=DIVERGING,
        vmin=-limit,
        vmax=limit,
        linewidths=2,
        linecolor="white",
        xticklabels=ALL_16_CONCEPT_NAMES,
        yticklabels=EMOTION_NAMES,
        cbar_kws={"label": "Trọng số W"},
        ax=ax,
    )
    # Chọn chữ đen hoặc trắng theo độ tương phản với màu nền của từng ô
    for text, color in zip(ax.texts, ax.collections[0].get_facecolors()):
        text.set_color("white" if relative_luminance(color) < 0.18 else INK)
    # Khoảng trắng tách 8 concepts âm học với 3 concepts VAD
    n_acoustic = len(ACOUSTIC_CONCEPT_NAMES)
    ax.axvline(n_acoustic, color="white", linewidth=8)
    ax.set_title(
        f"Trọng số của lớp phân loại cảm xúc: {n_acoustic} concepts âm học và "
        f"{len(ALL_16_CONCEPT_NAMES) - n_acoustic} concepts VAD (trung bình {NUM_FOLDS} fold)",
        loc="left", fontsize=13, fontweight="bold", pad=12,
    )
    ax.tick_params(length=0)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[Đã lưu] Heatmap trọng số tại: {output_path}")


def run_progressive_intervention_curve(
    c_pred: np.ndarray,
    c_true: np.ndarray,
    y_true: np.ndarray,
    weights: np.ndarray,
    biases: np.ndarray,
    fold_ids: np.ndarray,
    output_path: Path,
):
    """
    Mô phỏng can thiệp từng bước (Test-time Concept Intervention):
    Thay thế lần lượt các concept bằng giá trị Ground-truth và đo WA (%), UA (%).
    Mỗi câu dùng trọng số của đúng fold test chứa nó; dùng trọng số trung bình 5 fold
    sẽ làm rò rỉ dữ liệu test.
    """
    num_concepts = c_pred.shape[1]
    # Sắp xếp concept theo tầm quan trọng (độ lớn trọng số |W| x sai số trung bình)
    abs_err = np.mean(np.abs(c_true - c_pred), axis=0)
    weight_importance = np.mean(np.abs(weights.mean(axis=0)), axis=0)
    concept_order = np.argsort(-(abs_err * weight_importance))

    wa_list, ua_list = [], []
    c_curr = c_pred.copy()
    for k in range(num_concepts + 1):
        if k > 0:
            idx = concept_order[k - 1]
            c_curr[:, idx] = c_true[:, idx]
        preds = predict_per_fold(c_curr, weights, biases, fold_ids)
        wa_list.append(accuracy_score(y_true, preds) * 100.0)
        ua_list.append(recall_score(y_true, preds, average="macro") * 100.0)

    step_names = ["Chưa thay"] + [f"+ {ALL_16_CONCEPT_NAMES[i]}" for i in concept_order]
    for name, wa, ua in zip(step_names, wa_list, ua_list):
        print(f"  {name.ljust(22)} WA {wa:5.2f} | UA {ua:5.2f}")

    steps = np.arange(num_concepts + 1)
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for values, color, marker, label in (
        (ua_list, COLOR_UA, "o", "UA"),
        (wa_list, COLOR_WA, "s", "WA"),
    ):
        ax.plot(steps, values, color=color, marker=marker, linewidth=2, markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
        peak = int(np.argmax(values))
        ax.annotate(f"{values[0]:.1f}", (0, values[0]), xytext=(-10, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=10)
        ax.annotate(f"{values[peak]:.1f}", (peak, values[peak]), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=10)
        ax.annotate(f"{label} {values[-1]:.1f}", (steps[-1], values[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=10)
    ax.set_xticks(steps, step_names, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.7, num_concepts + 1.0)
    ax.margins(y=0.15)
    ax.set_xlabel("Concept được thay bằng nhãn thật, cộng dồn từ trái sang phải")
    ax.set_ylabel("Độ chính xác (%)")
    ax.set_title(
        f"Can thiệp concept trên CBM {num_concepts} concepts ({NUM_FOLDS}-fold LOSO)",
        loc="left", fontsize=13, fontweight="bold", pad=12,
    )
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper right", ncols=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[Đã lưu] Đường cong can thiệp concept tại: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phân tích khả năng giải thích & can thiệp CBM")
    parser.add_argument("--results_dir", type=str, default=str(ROOT_DIR / "results"))
    parser.add_argument("--features_dir", type=str, default=str(ROOT_DIR / "extracted_features"))
    parser.add_argument("--checkpoints_dir", type=str, default=str(ROOT_DIR / "checkpoints"))
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    npz_path = res_dir / "cbm_16_predictions.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Chưa tìm thấy {npz_path}. Vui lòng chạy experiments/train_eval_loso.py trước."
        )

    data = np.load(npz_path)
    fold_weights, fold_biases = load_fold_classifiers(Path(args.checkpoints_dir))

    # train_eval_loso.py ghép kết quả theo thứ tự session 1..5
    sessions = pd.read_csv(
        Path(args.features_dir) / "concepts_acoustic_vad_16.csv", usecols=["session"]
    )["session"].values
    fold_ids = np.sort(sessions) - 1

    # Chặn trường hợp vẽ từ checkpoint, dự đoán và JSON của các lần chạy khác nhau
    with open(res_dir / "loso_comparison_results.json", encoding="utf-8") as f:
        reported_wa = json.load(f)["models"]["Proposed_11_Optimal_CBM"]["WA (%)"]
    preds = predict_per_fold(data["c_pred"], fold_weights, fold_biases, fold_ids)
    actual_wa = accuracy_score(data["y_true"], preds) * 100.0
    if abs(actual_wa - reported_wa) > 0.01:
        raise ValueError(
            f"Checkpoint cho WA = {actual_wa:.2f}% nhưng file JSON ghi {reported_wa:.2f}%. "
            "Các file không cùng một lần chạy, hãy chạy lại experiments/train_eval_loso.py."
        )

    plot_global_weight_heatmap(
        weights=fold_weights.mean(axis=0),
        output_path=res_dir / "global_explanation_heatmap.png",
    )
    run_progressive_intervention_curve(
        c_pred=data["c_pred"],
        c_true=data["c_true"],
        y_true=data["y_true"],
        weights=fold_weights,
        biases=fold_biases,
        fold_ids=fold_ids,
        output_path=res_dir / "concept_intervention_curve.png",
    )
