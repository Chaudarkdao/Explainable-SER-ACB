from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent  # thư mục project_main
d = pd.read_csv(ROOT / "extracted_features" / "concepts_acoustic_vad_16.csv")
nho = d[d.Energy_Mean < 50]
print(nho.Energy_Mean.corr(nho.Pause_Ratio))   # -0.857
lech = []
for seed in (42, 0, 1, 2, 3):
    r = np.load(ROOT / "results" / "report" / f"loso_cbm11_seed{seed}.npz")
    hieu = r["c_pred"][:, 2] - r["c_true"][:, 2]   # cột 2 = độ to
    lech.append([hieu[d.session == s].mean() for s in range(1, 6)])
print(np.mean(lech, axis=0).round(2)) 