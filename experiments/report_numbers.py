"""
Tính mọi con số của Pipeline 2 trong báo cáo LaTeX từ các dự đoán do report_runs.py lưu.

Quy ước theo mục "Giao thức đánh giá" của báo cáo:
- mỗi chỉ số là trung bình của 5 lần huấn luyện (5 seed); "+-" là độ lệch chuẩn trên năm fold;
- UA gộp tính trên toàn bộ câu cùng lúc; KTC 95% bằng bootstrap theo cặp trên hội thoại, 2000 lần.

  python experiments/report_numbers.py

Ghi results/report/numbers.json và results/report/pipeline2_predictions.csv.
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from report_runs import ALL_16_CONCEPT_NAMES as NAMES
from report_runs import OUT_DIR, ROOT_DIR, SEEDS, load_data

EMO = ["neu", "ang", "sad", "hap"]
K = len(NAMES)
LEVEL = 0.43  # ngưỡng thấp / bình thường / cao, giống Pipeline 1
df, _, _, y, play = load_data()
session = df["session"].to_numpy()
scripted = play != ""
dialog = df["utt_id"].str.rsplit("_", n=1).str[0].to_numpy()
out = {}


def recalls(yt, yp):
    return np.array([(yp[yt == k] == k).mean() for k in range(4)])


def ua(yt, yp):
    return recalls(yt, yp).mean()


def load(stage, kind):
    return [dict(np.load(OUT_DIR / f"{stage}_{kind}_seed{s}.npz")) for s in SEEDS]


runs = {k: load("loso", k) for k in ("cbm11", "blackbox", "vad3", "acoustic8", "eg88_cbm", "eg88_direct")}
preds = {k: np.stack([r["pred"] for r in v]) for k, v in runs.items()}
for k, p in preds.items():
    assert p.min() >= 0, k


# ---------------------------------------------------------------- độ chính xác
def summary(P):
    fold_ua = np.array([[ua(y[session == f], p[session == f]) for f in range(1, 6)] for p in P]).mean(0)
    fold_wa = np.array([[(y[session == f] == p[session == f]).mean() for f in range(1, 6)] for p in P]).mean(0)
    fold_f1 = np.array(
        [[f1_score(y[session == f], p[session == f], average="macro") for f in range(1, 6)] for p in P]
    ).mean(0)
    pooled = np.array([ua(y, p) for p in P])
    return {
        "UA_fold_mean": fold_ua.mean(), "UA_fold_sd": fold_ua.std(ddof=1), "UA_by_fold": fold_ua,
        "WA_fold_mean": fold_wa.mean(), "WA_fold_sd": fold_wa.std(ddof=1),
        "F1_fold_mean": fold_f1.mean(), "F1_fold_sd": fold_f1.std(ddof=1),
        "UA_pooled": pooled.mean(), "UA_pooled_by_seed": pooled, "UA_pooled_seed_sd": pooled.std(ddof=1),
        "WA_pooled": np.mean([(y == p).mean() for p in P]),
        "F1_pooled": np.mean([f1_score(y, p, average="macro") for p in P]),
        "recall_pooled": np.mean([recalls(y, p) for p in P], 0),
        "UA_impro": np.mean([ua(y[~scripted], p[~scripted]) for p in P]),
        "UA_script": np.mean([ua(y[scripted], p[scripted]) for p in P]),
    }


out["accuracy"] = {k: summary(p) for k, p in preds.items()}
out["confusion_cbm11"] = np.mean([confusion_matrix(y, p, normalize="true") for p in preds["cbm11"]], 0)
out["confusion_blackbox"] = np.mean([confusion_matrix(y, p, normalize="true") for p in preds["blackbox"]], 0)
out["n"] = {"utt": len(y), "impro": int((~scripted).sum()), "script": int(scripted.sum()),
            "dialogs": len(set(dialog))}

# ---------------------------------------------------------------- bootstrap theo hội thoại
uniq, dcode = np.unique(dialog, return_inverse=True)
rng = np.random.default_rng(0)
COUNTS = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(2000)])


def boot_ua(P, mask=None):
    """UA gộp trung bình theo seed trên 2000 mẫu hội thoại (cùng các mẫu cho mọi mô hình)."""
    mask = np.ones(len(y), bool) if mask is None else mask
    total = np.zeros(len(COUNTS))
    for p in P:
        for k in range(4):
            sel = mask & (y == k)
            n = np.bincount(dcode[sel], minlength=len(uniq))
            h = np.bincount(dcode[sel & (p == k)], minlength=len(uniq))
            total += (COUNTS @ h) / (COUNTS @ n) / 4
    return total / len(P)


def diff(A, B, mask=None):
    m = np.ones(len(y), bool) if mask is None else mask
    point = np.mean([ua(y[m], p[m]) for p in A]) - np.mean([ua(y[m], p[m]) for p in B])
    d = boot_ua(A, mask) - boot_ua(B, mask)
    pval = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {"points": point * 100, "ci": np.percentile(d, [2.5, 97.5]) * 100, "p": pval}


C, B = preds["cbm11"], preds["blackbox"]
out["diff"] = {
    "blackbox - cbm11": diff(B, C),
    "blackbox - cbm11, impro": diff(B, C, ~scripted),
    "blackbox - cbm11, script": diff(B, C, scripted),
    "cbm11 - vad3": diff(C, preds["vad3"]),
    "cbm11 - acoustic8": diff(C, preds["acoustic8"]),
    "cbm11 - eg88_cbm": diff(C, preds["eg88_cbm"]),
    "eg88_direct - cbm11": diff(preds["eg88_direct"], C),
    "eg88_cbm - eg88_direct": diff(preds["eg88_cbm"], preds["eg88_direct"]),
}

# ---------------------------------------------------------------- kịch bản chưa gặp
if all((OUT_DIR / f"holdout_{k}_seed{s}.npz").exists() for k in ("cbm11", "blackbox") for s in SEEDS):
    hold = {}
    indep = {}
    for k in ("cbm11", "blackbox"):
        h = np.stack([r["pred"] for r in load("holdout", k)])
        indep[k] = np.where(scripted, h, preds[k])
        hold[k] = {
            "UA_script_seen": np.mean([ua(y[scripted], p[scripted]) for p in preds[k]]),
            "UA_script_unseen": np.mean([ua(y[scripted], p[scripted]) for p in h]),
            "UA_all_standard": np.mean([ua(y, p) for p in preds[k]]),
            "UA_all_script_independent": np.mean([ua(y, p) for p in indep[k]]),
            "drop_script": diff(preds[k], indep[k], scripted),
        }
    hold["gap_script_independent"] = diff(indep["blackbox"], indep["cbm11"])
    hold["gap_unseen_script"] = diff(indep["blackbox"], indep["cbm11"], scripted)
    out["script_holdout"] = hold


# ---------------------------------------------------------------- khái niệm
def ccc(a, b):
    return 2 * np.cov(a, b, bias=True)[0, 1] / (a.var() + b.var() + (a.mean() - b.mean()) ** 2)


R = runs["cbm11"]
rows = {}
for j, name in enumerate(NAMES):
    t = R[0]["c_true"][:, j]
    H = [r["c_pred"][:, j] for r in R]
    rows[name] = {
        "PCC": np.mean([np.corrcoef(t, h)[0, 1] for h in H]),
        "MAE": np.mean([np.abs(t - h).mean() for h in H]),
        "R2": np.mean([1 - ((t - h) ** 2).sum() / ((t - t.mean()) ** 2).sum() for h in H]),
        "CCC": np.mean([ccc(t, h) for h in H]),
        "spread": np.mean([h.std() / t.std() for h in H]),
        "train_PCC": np.mean([r["train_pcc"][:, j].mean() for r in R]),
        "level_match": np.mean([(np.digitize(t, [-LEVEL, LEVEL]) == np.digitize(h, [-LEVEL, LEVEL])).mean() for h in H]),
        "PCC_by_session": np.mean(
            [[np.corrcoef(t[session == f], h[session == f])[0, 1] for f in range(1, 6)] for h in H], 0),
        "bias_by_session": np.mean([[(h - t)[session == f].mean() for f in range(1, 6)] for h in H], 0),
        "true_mean_by_session": [t[session == f].mean() for f in range(1, 6)],
    }
out["concepts"] = rows
out["concept_mean"] = {m: np.mean([rows[n][m] for n in NAMES]) for m in ("PCC", "MAE", "R2", "spread", "train_PCC")}
W_mean = np.mean([r["W"].mean(0) for r in R], 0)
out["weights"] = {e: dict(zip(NAMES, W_mean[i])) for i, e in enumerate(EMO)}
out["bias"] = dict(zip(EMO, np.mean([r["b"].mean(0) for r in R], 0)))
share = np.abs(W_mean).sum(0) / np.abs(W_mean).sum()
out["weight_share"] = dict(zip(NAMES, share))
Wall = np.stack([r["W"][f] for r in R for f in range(5)])  # 25 mô hình
out["weight_sign_agreement"] = {
    e: dict(zip(NAMES, (np.sign(Wall[:, i]) == np.sign(W_mean[i])).mean(0))) for i, e in enumerate(EMO)
}

stable = (np.sign(Wall) == np.sign(W_mean)).all(0)
# mọi trọng số trung bình lớn hơn mức này giữ nguyên dấu ở cả 25 mô hình
out["largest_weight_with_unstable_sign"] = np.abs(W_mean)[~stable].max()

# ---------------------------------------------------------------- lời giải thích
fold = session - 1
n_idx = np.arange(len(y))


def logits_of(r, c):
    return np.einsum("nk,nck->nc", c, r["W"][fold]) + r["b"][fold]


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def delete(r, order, p0):
    """Đặt dần từng khái niệm về 0 (trung bình của tập huấn luyện) theo thứ tự cho trước."""
    c, flips, probs = r["c_pred"].copy(), [], []
    for step in range(K):
        c[n_idx, order[:, step]] = 0.0
        z = logits_of(r, c)
        flips.append((z.argmax(1) != p0).mean())
        probs.append(softmax(z)[n_idx, p0].mean())
    return np.array(flips), np.array(probs)


acc = {m: [] for m in ("flip_top", "flip_rand", "flip_rev", "prob_top", "prob_rand", "prob_rev", "p0",
                       "n80", "ncited", "cited_match_ac", "cited_match_vad", "cited_ac_share", "cited_per_concept")}
tops, sets = [], []
for r in R:
    z = logits_of(r, r["c_pred"])
    p0 = z.argmax(1)
    assert (p0 == r["pred"]).mean() > 0.9995  # tổng đóng góp đúng bằng điểm của mô hình
    a = r["W"][fold][n_idx, p0] * r["c_pred"]
    order = np.argsort(-np.abs(a), 1)
    frac = np.take_along_axis(np.abs(a), order, 1) / np.abs(a).sum(1, keepdims=True)
    acc["n80"].append(((np.cumsum(frac, 1) < 0.8).sum(1) + 1).mean())
    cited = frac[:, :3] >= 0.10
    cited[:, 0] = True
    acc["ncited"].append(cited.sum(1).mean())
    M = np.zeros_like(a, bool)
    np.put_along_axis(M, order[:, :3], cited, 1)
    sets.append(M)
    tops.append(order[:, 0])
    same = np.digitize(r["c_true"], [-LEVEL, LEVEL]) == np.digitize(r["c_pred"], [-LEVEL, LEVEL])
    acc["cited_match_ac"].append(same[:, :8][M[:, :8]].mean())
    acc["cited_match_vad"].append(same[:, 8:][M[:, 8:]].mean())
    acc["cited_ac_share"].append(M[:, :8].sum() / M.sum())
    acc["cited_per_concept"].append(M.mean(0))
    acc["p0"].append(softmax(z)[n_idx, p0].mean())
    f, p = delete(r, order, p0)
    acc["flip_top"].append(f), acc["prob_top"].append(p)
    f, p = delete(r, order[:, ::-1], p0)
    acc["flip_rev"].append(f), acc["prob_rev"].append(p)
    g = np.random.default_rng(1)
    fr = [delete(r, np.argsort(g.random((len(y), K)), 1), p0) for _ in range(10)]
    acc["flip_rand"].append(np.mean([q[0] for q in fr], 0)), acc["prob_rand"].append(np.mean([q[1] for q in fr], 0))
faith = {k: np.mean(v, 0) for k, v in acc.items()}
for k in ("top", "rand", "rev"):
    faith[f"AOPC_{k}"] = faith["p0"] - faith[f"prob_{k}"].mean()
faith["cited_per_concept"] = dict(zip(NAMES, faith["cited_per_concept"]))
pairs = [(i, j) for i in range(len(R)) for j in range(i + 1, len(R))]
faith["seed_same_prediction"] = np.mean([(C[i] == C[j]).mean() for i, j in pairs])
faith["seed_same_top"] = np.mean([(tops[i] == tops[j]).mean() for i, j in pairs])
faith["seed_jaccard"] = np.mean([((sets[i] & sets[j]).sum(1) / (sets[i] | sets[j]).sum(1)).mean() for i, j in pairs])
out["explanations"] = faith


# ---------------------------------------------------------------- sửa khái niệm
def intervene(cols):
    P = []
    for r in R:
        c = r["c_pred"].copy()
        c[:, cols] = r["c_true"][:, cols]
        P.append(logits_of(r, c).argmax(1))
    return np.stack(P)


single = {}
for j, name in enumerate(NAMES):
    P = intervene([j])
    single[name] = diff(P, C)
order = ["Valence", "Dominance", "Arousal", "Spectral_Slope_Low", "Energy_Mean", "Pitch_Variance",
         "Spectral_Centroid", "Pause_Ratio", "HNR", "Pitch_Mean", "Energy_Variance"]
cumulative = [{"added": "none", "UA": np.mean([ua(y, p) for p in C]), "WA": np.mean([(y == p).mean() for p in C])}]
for s in range(1, K + 1):
    P = intervene([NAMES.index(n) for n in order[:s]])
    cumulative.append({"added": order[s - 1], "UA": np.mean([ua(y, p) for p in P]), "WA": np.mean([(y == p).mean() for p in P])})
P_all, P_ac, P_vad = intervene(list(range(K))), intervene(list(range(8))), intervene([8, 9, 10])
out["intervention"] = {
    "single": single, "cumulative": cumulative,
    "all": diff(P_all, C), "acoustic": diff(P_ac, C), "vad": diff(P_vad, C),
    "recall_after_valence": np.mean([recalls(y, p) for p in intervene([8])], 0),
    "recall_after_all": np.mean([recalls(y, p) for p in P_all], 0),
}

# ---------------------------------------------------------------- ví dụ: một câu dự đoán đúng (seed 42)
r = R[0]
prob = softmax(logits_of(r, r["c_pred"]))
uid = "Ses05F_script01_1_M001"  # cùng câu với ví dụ của Pipeline 1
i = int(np.flatnonzero(df["utt_id"] == uid)[0])
k = prob[i].argmax()
out["example"] = {
    "utt_id": uid, "true": EMO[y[i]], "pred": EMO[k], "prob": dict(zip(EMO, prob[i])),
    "intercept": r["b"][fold[i], k], "score": logits_of(r, r["c_pred"])[i, k],
    "concepts": {n: {"W": r["W"][fold[i], k, j], "c_pred": r["c_pred"][i, j], "a": r["W"][fold[i], k, j] * r["c_pred"][i, j],
                     "c_true": r["c_true"][i, j], "raw": df[n].iloc[i]} for j, n in enumerate(NAMES)},
}


def plain(o):
    if isinstance(o, dict):
        return {str(a): plain(b) for a, b in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [plain(b) for b in o]
    return round(float(o), 5) if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else o


out = plain(out)
(OUT_DIR / "numbers.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
table = df[["utt_id", "session", "type", "label_4class"]].rename(columns={"label_4class": "y_true"})
for s, p in zip(SEEDS, C):
    table[f"cbm_seed{s}"] = [EMO[q] for q in p]
for s, p in zip(SEEDS, B):
    table[f"blackbox_seed{s}"] = [EMO[q] for q in p]
table.to_csv(OUT_DIR / "pipeline2_predictions.csv", index=False)
print("Đã ghi", (OUT_DIR / "numbers.json").relative_to(ROOT_DIR))
