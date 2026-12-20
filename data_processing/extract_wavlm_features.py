# """
# Giai đoạn 2 (Phương án 1 & Phương án B): Trích xuất 4 nguồn đặc trưng từ mô hình microsoft/wavlm-large (24 tầng)
# trên GPU và lưu trữ vào thư mục extracted_features/:
# 1. wavlm_large_embeddings.npz: Trung bình 12 tầng cuối (Layers 13..24) -> (5531, 1024)
# 2. wavlm_large_4streams.npz: 4 luồng đặc trưng chuyên biệt cho kiến trúc Multi-Stream Bottleneck Fusion -> (5531, 4, 1024)
#    - Stream 0 (First-12 Mean : Layers 1..12)  : Trung bình theo T của 12 tầng đầu (giàu thông tin âm học vật lý F0, Energy, HNR).
#    - Stream 1 (Peak-12 Mean  : Layers 10..21) : Trung bình theo T của 12 tầng đỉnh siêu ngôn ngữ & cảm xúc.
#    - Stream 2 (Last-12 Mean  : Layers 13..24) : Trung bình theo T của 12 tầng cuối ngữ nghĩa - cảm xúc.
#    - Stream 3 (Temporal Std  : Layers 13..24) : Độ lệch chuẩn theo trục thời gian T của 12 tầng cuối (bắt sự biến thiên ngữ điệu).
# """

# import argparse
# from pathlib import Path
# import sys
# import numpy as np

# if hasattr(sys.stdout, "reconfigure"):
#     sys.stdout.reconfigure(encoding="utf-8")
# if hasattr(sys.stderr, "reconfigure"):
#     sys.stderr.reconfigure(encoding="utf-8")

# import pandas as pd
# import soundfile as sf
# import torch
# from tqdm import tqdm
# from transformers import AutoFeatureExtractor, WavLMModel


# @torch.no_grad()
# def extract_wavlm_embeddings(
#     dataset_root: Path,
#     output_dir: Path,
#     model_name: str = "microsoft/wavlm-large",
#     max_duration_sec: float = 15.0,
#     use_fp16: bool = True,
# ):
#     output_dir.mkdir(parents=True, exist_ok=True)
#     labels_csv = dataset_root / "labels_4class.csv"
#     df_meta = pd.read_csv(labels_csv)

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Đang tải mô hình {model_name} lên thiết bị: {device}...")

#     feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
#     model = WavLMModel.from_pretrained(model_name, output_hidden_states=True)
#     model = model.to(device)
#     model.eval()

#     embeddings_last12 = []
#     embeddings_4streams = []
#     utt_ids = []

#     for row in tqdm(df_meta.to_dict("records"), desc=f"Trích xuất 4 luồng đặc trưng {model_name}"):
#         wav_path = dataset_root / row["wav"]
#         speech, sr = sf.read(str(wav_path), dtype="float32")
#         if speech.ndim > 1:
#             speech = np.mean(speech, axis=1)

#         max_samples = int(max_duration_sec * sr)
#         if len(speech) > max_samples:
#             speech = speech[:max_samples]

#         inputs = feature_extractor(
#             speech,
#             sampling_rate=sr,
#             return_tensors="pt",
#             padding=False,
#         )
#         input_values = inputs.input_values.to(device)

#         with torch.amp.autocast(
#             device_type=device.type,
#             dtype=torch.bfloat16,
#             enabled=(use_fp16 and device.type == "cuda"),
#         ):
#             outputs = model(input_values)
#             tx_layers = outputs.hidden_states[1:]  # 24 tầng Transformer (L1..L24)
#             layer_means = torch.stack([h.squeeze(0).float().mean(dim=0) for h in tx_layers], dim=0)

#             first_12_mean = layer_means[0:12].mean(dim=0)   # Layers 1..12 Temporal Mean
#             peak_12_mean = layer_means[9:21].mean(dim=0)    # Layers 10..21 Temporal Mean
#             last_12_mean = layer_means[12:24].mean(dim=0)   # Layers 13..24 Temporal Mean

#             # Tính Độ lệch chuẩn dọc theo trục thời gian T (Temporal Std) trên trung bình 12 tầng cuối
#             last_12_seq = torch.stack(tx_layers[12:24], dim=0).mean(dim=0).squeeze(0).float()  # (T, 1024)
#             if last_12_seq.shape[0] > 1:
#                 last_12_std = last_12_seq.std(dim=0, unbiased=False)
#             else:
#                 last_12_std = torch.zeros_like(last_12_mean)

#             streams_stack = torch.stack(
#                 [first_12_mean, peak_12_mean, last_12_mean, last_12_std], dim=0
#             ).cpu().numpy()

#         embeddings_last12.append(last_12_mean.cpu().numpy())
#         embeddings_4streams.append(streams_stack)
#         utt_ids.append(row["utt_id"])

#     utt_ids_arr = np.array(utt_ids)
#     last12_arr = np.stack(embeddings_last12, axis=0).astype(np.float32)      # (5531, 1024)
#     streams4_arr = np.stack(embeddings_4streams, axis=0).astype(np.float32)  # (5531, 4, 1024)

#     out_last12 = output_dir / "wavlm_large_embeddings.npz"
#     np.savez_compressed(out_last12, utt_ids=utt_ids_arr, embeddings=last12_arr)
#     print(f"[Hoàn tất] Đã lưu {last12_arr.shape} (Last-12 Layers) tại: {out_last12}")

#     out_4streams = output_dir / "wavlm_large_4streams.npz"
#     np.savez_compressed(
#         out_4streams,
#         utt_ids=utt_ids_arr,
#         embeddings=streams4_arr,
#         stream_names=np.array([
#             "First12_L1_12_Mean",
#             "Peak12_L10_21_Mean",
#             "Last12_L13_24_Mean",
#             "Last12_L13_24_TemporalStd",
#         ]),
#     )
#     print(f"[Hoàn tất] Đã lưu {streams4_arr.shape} (4-Stream Features) tại: {out_4streams}")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Trích xuất 4 luồng đặc trưng WavLM-Large")
#     parser.add_argument("--dataset_root", type=str, default="IEMOCAP_preprocessed")
#     parser.add_argument("--output_dir", type=str, default="extracted_features")
#     parser.add_argument("--model_name", type=str, default="microsoft/wavlm-large")
#     parser.add_argument("--max_duration_sec", type=float, default=15.0)
#     args = parser.parse_args()

#     extract_wavlm_embeddings(
#         dataset_root=Path(args.dataset_root),
#         output_dir=Path(args.output_dir),
#         model_name=args.model_name,
#         max_duration_sec=args.max_duration_sec,
#     )
"""
Giai đoạn 2 (Phương án 5): Trích xuất đặc trưng Mean + Std Temporal Pooling (2048 chiều)
trên trung bình 12 tầng cuối (Layers 13..24) của mô hình microsoft/wavlm-large
trên GPU (RTX 4050) và lưu vào extracted_features/wavlm_large_last12_mean_std.npz.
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

    embeddings_mean_std = []
    utt_ids = []

    for row in tqdm(df_meta.to_dict("records"), desc=f"Trích xuất Mean+Std 12 tầng cuối {model_name}"):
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

        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=(use_fp16 and device.type == "cuda"),
        ):
            outputs = model(input_values)
            # Lấy 12 tầng Transformer cuối cùng (Layers 13..24)
            last_12_layers = outputs.hidden_states[-12:]  # 12 tensors of (1, T, 1024)
            # Trung bình 12 tầng cuối tại mỗi bước thời gian t -> (T, 1024)
            seq_repr = torch.stack(last_12_layers, dim=0).mean(dim=0).squeeze(0).float()

            # Tính Temporal Mean (1024) và Temporal Std (1024) theo trục thời gian T
            mean_t = seq_repr.mean(dim=0)
            if seq_repr.shape[0] > 1:
                std_t = seq_repr.std(dim=0, unbiased=False)
            else:
                std_t = torch.zeros_like(mean_t)

            # Ghép nối [Mean, Std] -> Vector 2048 chiều
            emb_2048 = torch.cat([mean_t, std_t], dim=-1).cpu().numpy()

        embeddings_mean_std.append(emb_2048)
        utt_ids.append(row["utt_id"])

    embeddings_arr = np.stack(embeddings_mean_std, axis=0)  # (5531, 2048)
    out_file = output_dir / "wavlm_large_last12_mean_std.npz"
    np.savez_compressed(out_file, utt_ids=np.array(utt_ids), embeddings=embeddings_arr)
    print(f"[Hoàn tất] Đã lưu {embeddings_arr.shape} (Mean+Std 12 tầng cuối = 2048 chiều) tại: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trích xuất đặc trưng Mean+Std 12 tầng cuối WavLM-Large")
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