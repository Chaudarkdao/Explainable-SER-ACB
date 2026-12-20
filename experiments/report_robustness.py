"""
Đo độ bền và tốc độ của Pipeline 2 trên 500 câu chọn ngẫu nhiên (số liệu cho báo cáo LaTeX).

Mỗi câu được biến đổi nhẹ (nhiễu trắng 30 dB và 20 dB SNR, giảm âm lượng 6 dB), đưa lại qua WavLM,
rồi dự đoán bằng mô hình của fold mà session của câu đó là tập kiểm thử (checkpoints/, seed 42).

  python experiments/report_robustness.py

Ghi results/report/robustness.json. Cần khoảng 2 GB VRAM; không chạy cùng lúc với huấn luyện.
"""

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, WavLMModel

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from models.blackbox_model import BlackBoxEmotionClassifier  # noqa: E402
from models.cbm_model import AcousticConceptBottleneckModel  # noqa: E402

N_UTT, MAX_SEC, MODEL = 500, 15.0, "microsoft/wavlm-large"
DEVICE = torch.device("cuda")
DATA = ROOT_DIR / "IEMOCAP_preprocessed"
EMOTION_MAP = {"neu": 0, "ang": 1, "sad": 2, "hap": 3}


def noisy(x, snr_db, rng):
    noise = rng.standard_normal(len(x)).astype(np.float32)
    scale = np.sqrt((x**2).mean() / (noise**2).mean() / 10 ** (snr_db / 10))
    return x + scale * noise


CONDITIONS = {
    "clean": lambda x, r: x,
    "noise_30dB": lambda x, r: noisy(x, 30, r),
    "noise_20dB": lambda x, r: noisy(x, 20, r),
    "gain_-6dB": lambda x, r: x * 10 ** (-6 / 20),
}

extractor = AutoFeatureExtractor.from_pretrained(MODEL)
wavlm = WavLMModel.from_pretrained(MODEL, output_hidden_states=True).to(DEVICE).eval()


@torch.no_grad()
def embed(x, sr):
    """Giống data_processing/extract_wavlm_13layers.py: trung bình tầng 12..24, rồi theo thời gian."""
    values = extractor(x[: int(MAX_SEC * sr)], sampling_rate=sr, return_tensors="pt").input_values.to(DEVICE)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        hidden = wavlm(values).hidden_states
        return torch.stack(hidden[len(hidden) // 2 :]).mean(0).mean(1).float()


models = {}
for fold in range(1, 6):
    ck = torch.load(ROOT_DIR / "checkpoints" / f"proposed_cbm16_fold{fold}.pt", map_location="cpu", weights_only=False)
    cbm = AcousticConceptBottleneckModel()
    cbm.load_state_dict(ck["model_state_dict"])
    bb = BlackBoxEmotionClassifier()
    bb.load_state_dict(torch.load(ROOT_DIR / "checkpoints" / f"baseline_blackbox_fold{fold}.pt",
                                  map_location="cpu", weights_only=False)["model_state_dict"])
    mean, scale = (torch.tensor(ck[k], dtype=torch.float32, device=DEVICE) for k in ("x_scaler_mean", "x_scaler_scale"))
    models[fold] = (cbm.to(DEVICE).eval(), bb.to(DEVICE).eval(), mean, scale)


@torch.no_grad()
def predict(e, fold):
    cbm, bb, mean, scale = models[fold]
    z = (e - mean) / scale
    return cbm(z)[1].argmax(1).item(), bb(z).argmax(1).item()


labels = pd.read_csv(DATA / "labels_4class.csv")
stored = np.load(ROOT_DIR / "extracted_features" / "wavlm_large_embeddings.npz", allow_pickle=True)["embeddings"]
pick = np.sort(np.random.default_rng(0).choice(len(labels), N_UTT, replace=False))
y = labels["label_4class"].map(EMOTION_MAP).to_numpy()[pick]
pred = {c: np.zeros((N_UTT, 2), int) for c in CONDITIONS}
max_diff, seconds = 0.0, []
for n, i in enumerate(pick):
    row = labels.iloc[i]
    start = time.perf_counter()
    x, sr = sf.read(str(DATA / row["wav"]), dtype="float32")
    for c, change in CONDITIONS.items():
        e = embed(change(x, np.random.default_rng(int(i))), sr)
        pred[c][n] = predict(e, int(row["session"]))
        if c == "clean":
            seconds.append(time.perf_counter() - start)  # đọc tệp + WavLM + CBM + hộp đen
            max_diff = max(max_diff, float(np.abs(e.cpu().numpy()[0] - stored[i]).max()))


def ua(p):
    return float(np.mean([(p[y == k] == k).mean() for k in range(4)]))


out = {
    "n": N_UTT, "max_abs_diff_vs_stored_embedding": max_diff,
    "ms_per_utterance_median": float(np.median(seconds[10:]) * 1000),
    "ms_per_utterance_mean": float(np.mean(seconds[10:]) * 1000),
    "mean_duration_s": float(labels.iloc[pick]["duration"].mean()),
    "gpu": torch.cuda.get_device_name(),
}
for m, name in enumerate(("cbm", "blackbox")):
    out[name] = {
        c: {"changed": float((p[:, m] != pred["clean"][:, m]).mean()), "UA": ua(p[:, m])} for c, p in pred.items()
    }
(ROOT_DIR / "results" / "report" / "robustness.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
