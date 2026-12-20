"""
So sánh Pipeline 2 có và không có cross-fitting, từ các tệp do cross_fitting.py lưu.

Ba bản dùng chung g và chung khái niệm dự đoán lúc kiểm thử, chỉ khác f:
  original  f của train_eval_loso.py (số đang có trong báo cáo)
  control   f học trên khái niệm của dữ liệu g đã học, cùng khởi tạo với bản crossfit
  crossfit  f học trên khái niệm do g chưa học câu đó dự đoán

Quy ước giống report_numbers.py: trung bình 5 seed, KTC 95% bằng bootstrap theo cặp trên 151 hội thoại.

  python experiments/cross_fitting_numbers.py

Ghi results/report/crossfit_numbers.json.
"""

from itertools import combinations
import json

import numpy as np
from sklearn.metrics import f1_score

from report_runs import ALL_16_CONCEPT_NAMES as NAMES
from report_runs import OUT_DIR, SEEDS, load_data

K, LEVEL, VAL = len(NAMES), 0.43, NAMES.index("Valence")
df, _, _, y, play = load_data()
session, scripted = df["session"].to_numpy(), play != ""
fold, idx = session - 1, np.arange(len(y))
X = [dict(np.load(OUT_DIR / f"crossfit_cbm11_seed{s}.npz")) for s in SEEDS]
L = [dict(np.load(OUT_DIR / f"loso_cbm11_seed{s}.npz")) for s in SEEDS]
BLACKBOX = [np.load(OUT_DIR / f"loso_blackbox_seed{s}.npz")["pred"] for s in SEEDS]
MODELS = {
    "original": [(r["W"], r["b"]) for r in L],
    "control": [(r["W_control"], r["b_control"]) for r in X],
    "crossfit": [(r["W"], r["b"]) for r in X],
}


def logits(W, b, c):
    return np.einsum("nk,nck->nc", c, W[fold]) + b[fold]


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def ua(p, m=slice(None)):
    return np.mean([(p[m][y[m] == k] == k).mean() for k in range(4)])


# ------------------------------------------------------------ bootstrap theo hội thoại
uniq, dcode = np.unique(df["utt_id"].str.rsplit("_", n=1).str[0].to_numpy(), return_inverse=True)
rng = np.random.default_rng(0)
COUNTS = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(2000)])


def boot(P, m):
    total = 0
    for p in P:
        for k in range(4):
            sel = m & (y == k)
            hit = np.bincount(dcode[sel & (p == k)], minlength=len(uniq))
            total = total + (COUNTS @ hit) / (COUNTS @ np.bincount(dcode[sel], minlength=len(uniq))) / 4
    return total / len(P)


def diff(A, B, m=None):
    m = np.ones(len(y), bool) if m is None else m
    d = boot(A, m) - boot(B, m)
    return {
        "points": 100 * (np.mean([ua(p, m) for p in A]) - np.mean([ua(p, m) for p in B])),
        "ci": np.percentile(d, [2.5, 97.5]) * 100,
        "p": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())),
    }


# ------------------------------------------------------------ từng bản
def describe(models):
    rows, preds, tops, sets = [], [], [], []
    for r, (W, b) in zip(X, models):
        c, t = r["c_pred"], r["c_true"]
        z = logits(W, b, c)
        p, prob = z.argmax(1), softmax(z)
        a = np.abs(W[fold][idx, p] * c)
        order = np.argsort(-a, 1)
        share = np.take_along_axis(a, order, 1) / a.sum(1, keepdims=True)
        cited = share[:, :3] >= 0.10
        cited[:, 0] = True
        M = np.zeros_like(a, bool)
        np.put_along_axis(M, order[:, :3], cited, 1)
        same = np.digitize(c, [-LEVEL, LEVEL]) == np.digitize(t, [-LEVEL, LEVEL])
        c1, c3, cv = c.copy(), c.copy(), c.copy()
        c1[idx, order[:, 0]] = 0
        np.put_along_axis(c3, order[:, :3], 0, 1)
        cv[:, VAL] = t[:, VAL]
        conf, ok = prob.max(1), p == y
        bins = np.minimum((conf * 10).astype(int), 9)
        ece = sum(abs(conf[bins == q].mean() - ok[bins == q].mean()) * (bins == q).mean() for q in set(bins))
        rows.append({
            "UA_pooled": ua(p), "WA_pooled": ok.mean(), "F1_pooled": f1_score(y, p, average="macro"),
            "UA_impro": ua(p, ~scripted), "UA_script": ua(p, scripted),
            "recall": np.array([(p[y == k] == k).mean() for k in range(4)]),
            "UA_by_fold": np.array([ua(p, session == f) for f in range(1, 6)]),
            "confidence": conf.mean(), "ECE": ece, "NLL": -np.log(prob[idx, y]).mean(),
            "flip_top1": (logits(W, b, c1).argmax(1) != p).mean(),
            "flip_top3": (logits(W, b, c3).argmax(1) != p).mean(),
            "n80": ((np.cumsum(share, 1) < 0.8).sum(1) + 1).mean(), "n_cited": cited.sum(1).mean(),
            "cited_match_acoustic": same[:, :8][M[:, :8]].mean(), "cited_match_vad": same[:, 8:][M[:, 8:]].mean(),
            "cited_acoustic_share": M[:, :8].sum() / M.sum(),
            "UA_fix_valence": ua(logits(W, b, cv).argmax(1)), "UA_fix_all": ua(logits(W, b, t).argmax(1)),
            "weight_norm": np.abs(W).sum((1, 2)).mean(),
            "weight_share": np.abs(W).sum(1).mean(0) / np.abs(W).sum(1).mean(0).sum(),
        })
        preds.append(p), tops.append(order[:, 0]), sets.append(M)
    out = {k: np.mean([r[k] for r in rows], 0) for k in rows[0]}
    out["UA_pooled_by_seed"] = [r["UA_pooled"] for r in rows]
    out["UA_fold_mean"], out["UA_fold_sd"] = out["UA_by_fold"].mean(), out["UA_by_fold"].std(ddof=1)
    pairs = list(combinations(range(len(X)), 2))
    out["seed_same_prediction"] = np.mean([(preds[i] == preds[j]).mean() for i, j in pairs])
    out["seed_same_top"] = np.mean([(tops[i] == tops[j]).mean() for i, j in pairs])
    out["seed_jaccard"] = np.mean([((sets[i] & sets[j]).sum(1) / (sets[i] | sets[j]).sum(1)).mean() for i, j in pairs])
    return out, preds


res, P = {}, {}
for name, models in MODELS.items():
    res[name], P[name] = describe(models)
saved = {"original": [r["pred"] for r in L], "control": [r["pred_control"] for r in X], "crossfit": [r["pred"] for r in X]}
for name in MODELS:
    agree = np.mean([(a == b).mean() for a, b in zip(P[name], saved[name])])
    assert agree > 0.9995, (name, agree)

out = {
    "models": res,
    "concept_PCC_seen_by_f": {
        "in_sample": np.mean([r["insample_pcc"] for r in X]), "out_of_fold": np.mean([r["oof_pcc"] for r in X]),
        "test": np.mean([[np.corrcoef(r["c_true"][:, j], r["c_pred"][:, j])[0, 1] for j in range(K)] for r in X]),
        "in_sample_by_concept": dict(zip(NAMES, np.mean([r["insample_pcc"] for r in X], (0, 1)))),
        "out_of_fold_by_concept": dict(zip(NAMES, np.mean([r["oof_pcc"] for r in X], (0, 1)))),
    },
    "diff": {
        "crossfit - original": diff(P["crossfit"], P["original"]),
        "crossfit - control": diff(P["crossfit"], P["control"]),
        "crossfit - control, impro": diff(P["crossfit"], P["control"], ~scripted),
        "crossfit - control, script": diff(P["crossfit"], P["control"], scripted),
        "control - original": diff(P["control"], P["original"]),
        "blackbox - crossfit": diff(BLACKBOX, P["crossfit"]),
        "blackbox - original": diff(BLACKBOX, P["original"]),
    },
}
for r in out["models"].values():
    r["weight_share"] = dict(zip(NAMES, r["weight_share"]))


def plain(o):
    if isinstance(o, dict):
        return {k: plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [plain(v) for v in o]
    return round(float(o), 5)


out = plain(out)
(OUT_DIR / "crossfit_numbers.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

print("PCC khái niệm:", {k: v for k, v in out["concept_PCC_seen_by_f"].items() if not isinstance(v, dict)})
print(f"{'':24s}" + "".join(f"{m:>12s}" for m in MODELS))
for k, v in out["models"]["original"].items():
    if not isinstance(v, (list, dict)):
        print(f"{k:24s}" + "".join(f"{out['models'][m][k]:12.4f}" for m in MODELS))
for k in ("UA_by_fold", "UA_pooled_by_seed", "recall", "weight_share"):
    print(k)
    for m in MODELS:
        v = out["models"][m][k]
        print(f"   {m:10s}", [round(q, 3) for q in (v.values() if isinstance(v, dict) else v)])
for k, v in out["diff"].items():
    print(f"{k:28s} {v['points']:+.2f} điểm, KTC {v['ci'][0]:+.2f} đến {v['ci'][1]:+.2f}, p = {v['p']:.3f}")
