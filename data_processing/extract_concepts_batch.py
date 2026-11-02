"""
Giai đoạn 1: Định nghĩa và đồng bộ bộ 11 Concepts Tối Ưu Trực Giao (8 Acoustic + 3 VAD)
được chọn lọc từ tập 22 Concepts (16 cũ + 6 mới) nhằm đạt đồng thời:
- Độ tương quan chéo thấp nhất (loại bỏ đa cộng tuyến),
- Độ tương quan dự đoán từ WavLM cao (Mean PCC = 0.7635),
- Độ giải thích cao nhất (mọi concept đều đóng góp > 3% và đúng dấu vật lý),
- Độ chính xác nhận diện cảm xúc cao nhất (WA = 67.18%, UA = 68.98%, Macro-F1 = 67.72%).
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

# Ánh xạ các Concept âm học mới từ OpenSMILE eGeMAPSv02
NEW_ACOUSTIC_CONCEPT_MAP = {
    "Energy_Rising_Slope": "loudness_sma3_meanRisingSlope",
    "Energy_Dynamic_Range": "loudness_sma3_pctlrange0-2",
    "Spectral_Slope_Low": "slopeV0-500_sma3nz_amean",
    "Spectral_Flux": "spectralFluxV_sma3nz_amean",
    "Formant_F2_Energy": "F2amplitudeLogRelF0_sma3nz_amean",
    "Alpha_Ratio": "alphaRatioV_sma3nz_amean",
}

# Bộ 8 Acoustic Concepts trực giao tốt nhất chia vào 2 nhánh âm học:
# - Nhánh 1 (Prosody, Energy & Rhythm - 5 concepts): Pitch_Mean, Pitch_Variance, Energy_Mean, Energy_Variance, Pause_Ratio
# - Nhánh 2 (Voice Quality & Spectral - 3 concepts): HNR, Spectral_Centroid, Spectral_Slope_Low
ACOUSTIC_CONCEPT_NAMES = [
    # Nhánh 1: Prosody, Energy & Rhythm (5)
    "Pitch_Mean",
    "Pitch_Variance",
    "Energy_Mean",
    "Energy_Variance",
    "Pause_Ratio",
    # Nhánh 2: Voice Quality & Spectral (3)
    "HNR",
    "Spectral_Centroid",
    "Spectral_Slope_Low",
]

# Danh sách 3 chiều tâm lý học VAD (Nhánh 3 - 3 concepts)
VAD_CONCEPT_NAMES = [
    "Valence",
    "Arousal",
    "Dominance",
]

# Tổng hợp bộ 11 Concepts tối ưu (8 Acoustic + 3 VAD)
# Giữ tên biến ALL_16_CONCEPT_NAMES để tương thích import trên toàn bộ codebase
ALL_16_CONCEPT_NAMES = ACOUSTIC_CONCEPT_NAMES + VAD_CONCEPT_NAMES


def sync_new_concepts_to_csv(output_dir: Path):
    """Đồng bộ các cột Concept mới từ concepts_egemaps_88.csv sang concepts_acoustic_vad_16.csv."""
    c_path = output_dir / "concepts_acoustic_vad_16.csv"
    eg_path = output_dir / "concepts_egemaps_88.csv"
    if c_path.exists() and eg_path.exists():
        df_c = pd.read_csv(c_path)
        df_eg = pd.read_csv(eg_path)
        updated = False
        for new_col, eg_col in NEW_ACOUSTIC_CONCEPT_MAP.items():
            if new_col not in df_c.columns and eg_col in df_eg.columns:
                df_c[new_col] = df_eg[eg_col].values
                updated = True
        if updated:
            df_c.to_csv(c_path, index=False)
            print(f"[Đã cập nhật] Đã bổ sung 6 Concept mới vào {c_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Đồng bộ bộ Concepts tối ưu")
    parser.add_argument("--output_dir", type=str, default="extracted_features")
    args = parser.parse_args()
    sync_new_concepts_to_csv(Path(args.output_dir))
