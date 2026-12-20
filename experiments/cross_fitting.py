"""
Cross-fitting cho Pipeline 2: f học trên khái niệm do các g CHƯA học câu đó dự đoán.

Với mỗi session kiểm thử:
  1. Huấn luyện g và f như train_eval_loso.py (bản gốc, không cross-fitting).
  2. Lần lượt giấu từng session trong bốn session huấn luyện, huấn luyện một g trên ba session
     còn lại, rồi dự đoán khái niệm cho session bị giấu.
  3. Ghép bốn phần lại và huấn luyện f mới trên đó.
  4. Khi kiểm thử: khái niệm lấy từ g ở bước 1, quyết định lấy từ f ở bước 3.

g dùng lúc kiểm thử giống hệt bản gốc, nên mọi khác biệt chỉ đến từ f. Siêu tham số giữ nguyên.
Để so sánh cho sạch, một f đối chứng được huấn luyện bằng cùng hàm và cùng khởi tạo, nhưng trên
khái niệm mà g dự đoán cho chính dữ liệu huấn luyện của nó.

  python experiments/cross_fitting.py

Ghi results/report/crossfit_cbm11_seed*.npz. Tệp đã có thì bỏ qua.
"""

import time

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import TensorDataset

from report_runs import DEVICE, OUT_DIR, SEEDS, GpuLoader, load_data, report
from experiments.train_eval_loso import compute_class_weights, set_seed, train_and_eval_cbm_fold

EPOCHS_G, EPOCHS_F, BATCH, LR = 18, 30, 64, 1e-3  # như train_eval_loso.py


def train_f(C_hat, y, seed):
    """Bước 2 của train_and_eval_cbm_fold, nhưng nhận sẵn khái niệm dự đoán."""
    torch.manual_seed(seed)
    f = nn.Linear(C_hat.shape[1], 4).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=compute_class_weights(y).to(DEVICE))
    opt = torch.optim.AdamW(f.parameters(), lr=LR * 2, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_F)
    data = TensorDataset(torch.tensor(C_hat, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    loader = GpuLoader(data, BATCH, shuffle=True)
    for _ in range(EPOCHS_F):
        for c, t in loader:
            opt.zero_grad()
            loss_fn(f(c), t).backward()
            opt.step()
        sched.step()
    return f.weight.detach().cpu().numpy(), f.bias.detach().cpu().numpy()


def out_of_fold_concepts(X, C_std, y, session, test_session, seed):
    """Khái niệm của mỗi session huấn luyện, do g không học session đó (và session kiểm thử) dự đoán."""
    C_hat = np.full_like(C_std, np.nan)
    for hidden in sorted(set(session) - {test_session}):
        fit = (session != test_session) & (session != hidden)
        held = session == hidden
        assert set(session[fit]).isdisjoint({hidden, test_session}) and len(set(session[fit])) == 3
        sx = StandardScaler().fit(X[fit])
        torch.manual_seed(seed + int(hidden))
        # epochs_emotion=0: chỉ cần g, bỏ qua bước huấn luyện f
        C_hat[held] = train_and_eval_cbm_fold(
            sx.transform(X[fit]).astype(np.float32), C_std[fit], y[fit],
            sx.transform(X[held]).astype(np.float32), C_std[held], y[held],
            epochs_concept=EPOCHS_G, epochs_emotion=0, batch_size=BATCH, lr=LR, device=DEVICE,
        )[2]
    return C_hat


def main():
    df, X, concepts, y, _ = load_data()
    C, session = concepts["cbm11"], df["session"].to_numpy()
    n, k = C.shape
    for seed in SEEDS:
        path = OUT_DIR / f"crossfit_cbm11_seed{seed}.npz"
        start = time.time()
        if path.exists():
            report(f"[đã có] crossfit seed {seed}", y, np.load(path)["pred"], start)
            continue
        out = {
            "pred": np.full(n, -1), "pred_control": np.full(n, -1), "pred_original": np.full(n, -1),
            "c_pred": np.zeros((n, k), np.float32), "c_true": np.zeros((n, k), np.float32),
            "W": np.zeros((5, 4, k), np.float32), "b": np.zeros((5, 4), np.float32),
            "W_control": np.zeros((5, 4, k), np.float32), "b_control": np.zeros((5, 4), np.float32),
            "oof_pcc": np.zeros((5, k)), "insample_pcc": np.zeros((5, k)),
        }
        set_seed(seed)
        for fold in range(1, 6):
            te = session == fold
            tr = ~te
            sx, sc, imp = StandardScaler().fit(X[tr]), StandardScaler(), SimpleImputer(strategy="median")
            sc.fit(imp.fit_transform(C[tr]))
            C_std = sc.transform(imp.transform(C)).astype(np.float32)  # thang của bốn session huấn luyện
            X_tr = sx.transform(X[tr]).astype(np.float32)
            X_te = sx.transform(X[te]).astype(np.float32)

            model, out["pred_original"][te], c_te, _ = train_and_eval_cbm_fold(
                X_tr, C_std[tr], y[tr], X_te, C_std[te], y[te],
                epochs_concept=EPOCHS_G, epochs_emotion=EPOCHS_F, batch_size=BATCH, lr=LR, device=DEVICE,
            )
            with torch.no_grad():
                c_in = model.concept_predictor(torch.tensor(X_tr, device=DEVICE)).cpu().numpy()

            # fork_rng: phần thêm vào không làm đổi dãy số ngẫu nhiên của bản gốc ở fold sau
            with torch.random.fork_rng():
                base = 1000 * (seed + 1) + 10 * fold
                c_oof = out_of_fold_concepts(X, C_std, y, session, fold, base)[tr]
                assert np.isfinite(c_oof).all()
                for name, c_fit in (("", c_oof), ("_control", c_in)):
                    W, b = train_f(c_fit, y[tr], base)
                    out["W" + name][fold - 1], out["b" + name][fold - 1] = W, b
                    out["pred" + name][te] = (c_te @ W.T + b).argmax(1)

            out["c_pred"][te], out["c_true"][te] = c_te, C_std[te]
            for name, c_fit in (("oof_pcc", c_oof), ("insample_pcc", c_in)):
                out[name][fold - 1] = [np.corrcoef(C_std[tr][:, j], c_fit[:, j])[0, 1] for j in range(k)]

        ref = np.load(OUT_DIR / f"loso_cbm11_seed{seed}.npz")
        if (ref["pred"] != out["pred_original"]).any() or np.abs(ref["c_pred"] - out["c_pred"]).max() > 1e-5:
            raise ValueError(f"Seed {seed}: bản gốc chạy lại khác kết quả đã lưu, so sánh không còn hợp lệ.")
        np.savez_compressed(path, **out)
        for name in ("pred_original", "pred_control", "pred"):
            report(f"seed {seed} {name}", y, out[name], start)
        print(f"    PCC khái niệm mà f được học: {out['insample_pcc'].mean():.3f} -> {out['oof_pcc'].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
