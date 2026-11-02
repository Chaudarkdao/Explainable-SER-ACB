"""
Giai đoạn 5: Phân tích Khả năng Giải thích (Global & Local Explainability)
và Thử nghiệm Can thiệp Khái niệm (Test-time Concept Intervention) cho mô hình 16 Concepts CBM.
"""

import argparse
from pathlib import Path
import sys
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, recall_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data_processing.extract_concepts_batch import ALL_16_CONCEPT_NAMES

EMOTION_NAMES = ["Neutral (neu)", "Angry (ang)", "Sad (sad)", "Happy (hap)"]


def plot_global_weight_heatmap(weights: np.ndarray, output_path: Path):
    """
    Vẽ Heatmap ma trận trọng số W (4 cảm xúc x 16 concepts) của tầng phân loại cảm xúc.
    Giúp giải thích toàn cục quy luật âm học + VAD mà mô hình đã học.
    """
    plt.figure(figsize=(14, 5))
    sns.heatmap(
        weights,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        xticklabels=ALL_16_CONCEPT_NAMES,
        yticklabels=EMOTION_NAMES,
        cbar_kws={"label": "Trọng số đóng góp tuyến tính (W)"},
    )
    plt.title("Global Explanation: Ma trận Trọng số Giải thích của 16 Concepts (13 Acoustic + 3 VAD)")
    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[Đã lưu] Biểu đồ Global Explanation Heatmap tại: {output_path}")


def run_progressive_intervention_curve(
    c_pred: np.ndarray,
    c_true: np.ndarray,
    y_true: np.ndarray,
    weights: np.ndarray,
    biases: np.ndarray,
    output_path: Path,
):
    """
    Mô phỏng can thiệp từng bước (Test-time Concept Intervention):
    Thay thế lần lượt các concept bằng giá trị Ground-truth
    và đo mức tăng trưởng của WA (%) và UA (%).
    """
    num_samples, num_concepts = c_pred.shape
    # Sắp xếp concept theo tầm quan trọng (tổng độ lớn trọng số |W| x sai số trung bình)
    abs_err = np.mean(np.abs(c_true - c_pred), axis=0)
    weight_importance = np.mean(np.abs(weights), axis=0)
    concept_order = np.argsort(-(abs_err * weight_importance))

    wa_list = []
    ua_list = []
    c_curr = c_pred.copy()

    for k in range(num_concepts + 1):
        if k > 0:
            idx = concept_order[k - 1]
            c_curr[:, idx] = c_true[:, idx]
        logits = c_curr @ weights.T + biases
        preds = np.argmax(logits, axis=1)
        wa_list.append(accuracy_score(y_true, preds) * 100.0)
        ua_list.append(recall_score(y_true, preds, average="macro") * 100.0)

    plt.figure(figsize=(8, 5))
    steps = list(range(num_concepts + 1))
    plt.plot(steps, ua_list, marker="o", linewidth=2, label="Unweighted Accuracy (UA %)")
    plt.plot(steps, wa_list, marker="s", linewidth=2, linestyle="--", label="Weighted Accuracy (WA %)")
    plt.xlabel("Số lượng Concept được can thiệp (Test-time Intervention)")
    plt.ylabel("Độ chính xác (%)")
    plt.title("Hiệu quả Can thiệp Khái niệm (Concept Intervention) trên 16 Concepts")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[Đã lưu] Biểu đồ Test-time Concept Intervention tại: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phân tích khả năng giải thích & can thiệp CBM")
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    npz_path = res_dir / "cbm_16_predictions.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Chưa tìm thấy {npz_path}. Vui lòng chạy experiments/train_eval_loso.py trước."
        )

    data = np.load(npz_path)
    plot_global_weight_heatmap(
        weights=data["weights"],
        output_path=res_dir / "global_explanation_heatmap.png",
    )
    run_progressive_intervention_curve(
        c_pred=data["c_pred"],
        c_true=data["c_true"],
        y_true=data["y_true"],
        weights=data["weights"],
        biases=data["biases"],
        output_path=res_dir / "concept_intervention_curve.png",
    )

