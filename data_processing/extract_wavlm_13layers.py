"""
Giai đoạn 2: Trích xuất đặc trưng từ mô hình tiền huấn luyện microsoft/wavlm-large (1024 chiều)
trên GPU (RTX 4050) và lưu cache xuống ổ cứng để tăng tốc huấn luyện 5-fold LOSO.
Lấy trung bình 13 tầng cuối (tầng 12..24) và lưu vào extracted_features/wavlm_large_embeddings.npz,
là file mà experiments/train_eval_loso.py đọc để huấn luyện.
"""

import argparse
from pathlib import Path
import sys
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm
from transformers import AutoFeatureExtractor, WavLMModel


@torch.no_grad()
def extract_wavlm_embeddings(
    dataset_root: Path,
    output_dir: Path,
    model_name: str = "microsoft/wavlm-large",
    max_duration_sec: float = 15.0,
    use_fp16: bool = True,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_csv = dataset_root / "labels_4class.csv"
    df_meta = pd.read_csv(labels_csv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang tải mô hình {model_name} lên thiết bị: {device}...")

    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = WavLMModel.from_pretrained(model_name, output_hidden_states=True)
    model = model.to(device)
    model.eval()

    embeddings = []
    utt_ids = []

    for row in tqdm(df_meta.to_dict("records"), desc=f"Trích xuất {model_name}"):
        wav_path = dataset_root / row["wav"]
        speech, sr = sf.read(str(wav_path), dtype="float32")
        if speech.ndim > 1:
            speech = np.mean(speech, axis=1)

        # Cắt tối đa max_duration_sec giây để tránh tràn VRAM trên các câu quá dài
        max_samples = int(max_duration_sec * sr)
        if len(speech) > max_samples:
            speech = speech[:max_samples]

        inputs = feature_extractor(
            speech,
            sampling_rate=sr,
            return_tensors="pt",
            padding=False,
        )
        input_values = inputs.input_values.to(device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(use_fp16 and device.type == "cuda")):
            outputs = model(input_values)
            # Kết hợp trung bình các tầng ẩn nửa sau (tầng 12..24 của WavLM-Large)
            # để giữ đồng thời đặc trưng âm học (Acoustic) và ngữ nghĩa cảm xúc (VAD)
            hidden_states = outputs.hidden_states  # Tuple gồm (layer_0, ..., layer_N)
            n_layers = len(hidden_states)
            selected_layers = hidden_states[n_layers // 2 :]
            stacked = torch.stack(selected_layers, dim=0).mean(dim=0)  # (1, T, 1024)
            emb = stacked.mean(dim=1).squeeze(0).float().cpu().numpy()

        embeddings.append(emb)
        utt_ids.append(row["utt_id"])

    embeddings_arr = np.stack(embeddings, axis=0)  # (5531, 1024)
    out_file = output_dir / "wavlm_large_embeddings.npz"
    np.savez_compressed(out_file, utt_ids=np.array(utt_ids), embeddings=embeddings_arr)
    print(f"[Hoàn tất] Đã lưu {embeddings_arr.shape} embeddings tại: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trích xuất đặc trưng WavLM-Large")
    parser.add_argument("--dataset_root", type=str, default="IEMOCAP_preprocessed")
    parser.add_argument("--output_dir", type=str, default="extracted_features")
    parser.add_argument("--model_name", type=str, default="microsoft/wavlm-large")
    parser.add_argument("--max_duration_sec", type=float, default=15.0)
    args = parser.parse_args()

    extract_wavlm_embeddings(
        dataset_root=Path(args.dataset_root),
        output_dir=Path(args.output_dir),
        model_name=args.model_name,
        max_duration_sec=args.max_duration_sec,
    )

