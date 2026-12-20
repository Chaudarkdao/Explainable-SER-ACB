"""
Huấn luyện lại các cấu hình của Pipeline 2 với nhiều seed và lưu dự đoán từng câu,
để tính các con số trong báo cáo LaTeX (chương Pipeline 2 và chương so sánh).

Dùng lại nguyên các hàm huấn luyện trong train_eval_loso.py, không đổi siêu tham số.
Không ghi đè checkpoints/ hay các tệp kết quả sẵn có: mọi thứ nằm trong results/report/.

  python experiments/report_runs.py loso      # 6 cấu hình x 5 seed, leave-one-session-out
  python experiments/report_runs.py holdout   # CBM và hộp đen, bỏ vở kịch của câu kiểm thử

Seed được đặt lại trước mỗi cấu hình. Tệp đã có thì bỏ qua, nên chạy lại sẽ làm tiếp phần còn thiếu.
"""

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, recall_score
from sklearn.preprocessing import StandardScaler
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from experiments import train_eval_loso  # noqa: E402
from experiments.train_eval_loso import (  # noqa: E402
    ACOUSTIC_CONCEPT_NAMES,
    ALL_16_CONCEPT_NAMES,
    EMOTION_MAP,
    set_seed,
    train_and_eval_blackbox_fold,
    train_and_eval_cbm_fold,
    train_and_eval_direct_concepts_fold,
)

SEEDS = (42, 0, 1, 2, 3)
VAD = ["Valence", "Arousal", "Dominance"]
FEATURES = ROOT_DIR / "extracted_features"
OUT_DIR = ROOT_DIR / "results" / "report"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GpuLoader:
    """Thay DataLoader(TensorDataset, shuffle=True): dữ liệu nằm sẵn trên GPU nên nhanh hơn nhiều.

    Rút số ngẫu nhiên theo đúng thứ tự của DataLoader (base_seed, rồi seed của RandomSampler),
    nên các batch giống hệt và kết quả không đổi. Hàm check() xác nhận điều này.
    """

    def __init__(self, dataset, batch_size, shuffle):
        assert shuffle
        self.tensors = [t.to(DEVICE) for t in dataset.tensors]
        self.batch_size = batch_size

    def __iter__(self):
        torch.empty((), dtype=torch.int64).random_()
        g = torch.Generator()
        g.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
        order = torch.randperm(len(self.tensors[0]), generator=g).to(DEVICE)
        for i in range(0, len(order), self.batch_size):
            idx = order[i : i + self.batch_size]
            yield tuple(t[idx] for t in self.tensors)


train_eval_loso.DataLoader = GpuLoader


def check():
    """So CBM seed 42 với lần chạy đã lưu của train_eval_loso.py (dùng DataLoader gốc)."""
    ref = np.load(ROOT_DIR / "results" / "cbm_16_predictions.npz")
    new = np.load(OUT_DIR / "loso_cbm11_seed42.npz")
    diff = max(np.abs(ref["c_pred"] - new["c_pred"]).max(), np.abs(ref["weights"] - new["W"].mean(0)).max())
    print(f"Sai khác lớn nhất so với train_eval_loso.py (seed 42): {diff:.2e}", flush=True)
    if diff > 1e-5:
        raise ValueError("Kết quả khác lần chạy gốc.")


def load_data():
    df = pd.read_csv(FEATURES / "concepts_acoustic_vad_16.csv")
    eg = pd.read_csv(FEATURES / "concepts_egemaps_88.csv")
    npz = np.load(FEATURES / "wavlm_large_embeddings.npz", allow_pickle=True)
    utt = df["utt_id"].astype(str).to_numpy()
    if not (eg["utt_id"].astype(str).to_numpy() == utt).all():
        raise ValueError("Thứ tự câu trong bảng eGeMAPS khác bảng khái niệm.")
    key = next((k for k in npz.files if "utt" in k), None)
    if key is not None and not (npz[key].astype(str) == utt).all():
        raise ValueError("Thứ tự câu trong tệp embedding khác bảng khái niệm.")
    meta = {"utt_id", "session", "speaker", "gender", "type", "label_4class"}
    eg_cols = [c for c in eg.columns if c not in meta]
    concepts = {
        "cbm11": df[ALL_16_CONCEPT_NAMES],
        "vad3": df[VAD],
        "acoustic8": df[ACOUSTIC_CONCEPT_NAMES],
        "eg88_cbm": eg[eg_cols],
        "eg88_direct": eg[eg_cols],
    }
    concepts = {k: v.to_numpy(dtype=np.float32) for k, v in concepts.items()}
    y = df["label_4class"].map(EMOTION_MAP).to_numpy()
    # script01 / script02 / script03: ba vở kịch; chuỗi rỗng: ngẫu hứng
    play = df["utt_id"].str.extract(r"_(script\d\d)", expand=False).fillna("").to_numpy()
    return df, npz["embeddings"].astype(np.float32), concepts, y, play


def fit_predict(kind, X, concepts, y, tr, te):
    """Huấn luyện một mô hình trên tr, dự đoán trên te. Mọi phép chuẩn hoá chỉ khớp trên tr."""
    sx = StandardScaler()
    X_tr = sx.fit_transform(X[tr]).astype(np.float32)
    X_te = sx.transform(X[te]).astype(np.float32)
    if kind == "blackbox":
        return {"pred": train_and_eval_blackbox_fold(X_tr, y[tr], X_te, y[te], device=DEVICE)[1]}

    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    C = concepts[kind]
    C_tr = sc.fit_transform(imp.fit_transform(C[tr])).astype(np.float32)
    C_te = sc.transform(imp.transform(C[te])).astype(np.float32)
    if kind == "eg88_direct":
        return {"pred": train_and_eval_direct_concepts_fold(C_tr, y[tr], C_te, y[te], device=DEVICE)[1]}

    epochs = (35, 35) if kind == "eg88_cbm" else (18, 30)
    model, pred, c_pred, _ = train_and_eval_cbm_fold(
        X_tr, C_tr, y[tr], X_te, C_te, y[te],
        epochs_concept=epochs[0], epochs_emotion=epochs[1], device=DEVICE,
    )
    out = {"pred": pred}
    if kind == "cbm11":
        with torch.no_grad():
            c_tr_hat = model.concept_predictor(torch.tensor(X_tr, device=DEVICE)).cpu().numpy()
        out.update(
            c_pred=c_pred,
            c_true=C_te,
            W=model.emotion_classifier.weight.detach().cpu().numpy(),
            b=model.emotion_classifier.bias.detach().cpu().numpy(),
            # tương quan dự đoán - nhãn trên chính dữ liệu huấn luyện của g
            train_pcc=np.array([np.corrcoef(C_tr[:, j], c_tr_hat[:, j])[0, 1] for j in range(C_tr.shape[1])]),
        )
    return out


def report(name, y, pred, start):
    print(
        f"{name:34s} WA {accuracy_score(y, pred)*100:6.2f}  UA {recall_score(y, pred, average='macro')*100:6.2f}"
        f"  ({time.time()-start:5.0f} s)",
        flush=True,
    )


def run_loso():
    df, X, concepts, y, _ = load_data()
    session = df["session"].to_numpy()
    for seed in SEEDS:
        for kind in ("cbm11", "blackbox", "vad3", "acoustic8", "eg88_cbm", "eg88_direct"):
            path = OUT_DIR / f"loso_{kind}_seed{seed}.npz"
            start = time.time()
            if path.exists():
                report(f"[đã có] {kind} seed {seed}", y, np.load(path)["pred"], start)
                continue
            set_seed(seed)
            pred = np.full(len(y), -1)
            extra = {}
            if kind == "cbm11":
                k = len(ALL_16_CONCEPT_NAMES)
                extra = {
                    "c_pred": np.zeros((len(y), k), np.float32), "c_true": np.zeros((len(y), k), np.float32),
                    "W": np.zeros((5, 4, k), np.float32), "b": np.zeros((5, 4), np.float32),
                    "train_pcc": np.zeros((5, k)),
                }
            for fold in range(1, 6):
                te = session == fold
                out = fit_predict(kind, X, concepts, y, ~te, te)
                pred[te] = out["pred"]
                if kind == "cbm11":
                    extra["c_pred"][te], extra["c_true"][te] = out["c_pred"], out["c_true"]
                    for name in ("W", "b", "train_pcc"):
                        extra[name][fold - 1] = out[name]
            np.savez_compressed(path, pred=pred, **extra)
            report(f"{kind} seed {seed}", y, pred, start)
            if kind == "cbm11" and seed == 42:
                check()


def run_holdout():
    """Mỗi câu kịch bản được dự đoán bởi mô hình chưa từng học vở kịch của câu đó."""
    df, X, concepts, y, play = load_data()
    session = df["session"].to_numpy()
    scripted = play != ""
    for seed in SEEDS:
        for kind in ("cbm11", "blackbox"):
            path = OUT_DIR / f"holdout_{kind}_seed{seed}.npz"
            start = time.time()
            if path.exists():
                report(f"[đã có] holdout {kind} seed {seed}", y[scripted], np.load(path)["pred"][scripted], start)
                continue
            set_seed(seed)
            pred = np.full(len(y), -1)
            for fold in range(1, 6):
                for p in sorted(set(play[scripted])):
                    te = (session == fold) & (play == p)
                    tr = (session != fold) & (play != p)
                    if te.any():
                        pred[te] = fit_predict(kind, X, concepts, y, tr, te)["pred"]
            if (pred[scripted] < 0).any():
                raise ValueError("Còn câu kịch bản chưa được dự đoán.")
            np.savez_compressed(path, pred=pred)
            report(f"holdout {kind} seed {seed}", y[scripted], pred[scripted], start)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stages = {"loso": run_loso, "holdout": run_holdout}
    for stage in sys.argv[1:] or list(stages):
        stages[stage]()
