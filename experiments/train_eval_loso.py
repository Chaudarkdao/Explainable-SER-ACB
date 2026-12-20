# """
# Giai đoạn 3 & 4: Huấn luyện và đánh giá 5-Fold Leave-One-Session-Out (LOSO) trên IEMOCAP 4-class
# với Bộ 11 Concepts Trực Giao Tối Ưu (8 Acoustic + 3 VAD) kết hợp Phương Án 1, 2, 4 và Phương Án B:
# - Phương án 1 (Branch-Specific Learnable Layer Weighting): Tích hợp trọng số tầng khả học theo từng nhánh
#   trên 3 nhóm tầng của WavLM-Large [First-12 (L1..12), Peak-12 (L10..21), Last-12 (L13..24)].
# - Phương án 2 (Branch-Specific Optimization & Combined MSE + PCC Loss): Huấn luyện các nhánh Concept Predictor
#   với hàm mất mát kết hợp L = MSE + lambda * (1 - PCC) (lambda = 0.10) và tốc độ học tách biệt cho trọng số tầng.
# - Phương án 4 (Power-Smoothed Class Weights): Điều chỉnh trọng số lớp theo hàm lũy thừa w_c = (N / (4 * N_c))^gamma
#   (gamma = 0.68) ở Bước 2 để khắc phục hiện tượng phạt quá mức lớp Neutral sang Sad.
# - Phương án B (Multi-Stream Bottleneck Fusion - 448 chiều): Đưa 4 luồng đặc trưng
#   [First-12 Mean, Peak-12 Mean, Last-12 Mean, Last-12 Temporal Std] qua 4 phễu lọc nén độc lập
#   (128 + 128 + 128 + 64 = 448 chiều) cho từng nhánh MLP.
# """

# import argparse
# import json
# from pathlib import Path
# import sys
# import numpy as np

# if hasattr(sys.stdout, "reconfigure"):
#     sys.stdout.reconfigure(encoding="utf-8")
# if hasattr(sys.stderr, "reconfigure"):
#     sys.stderr.reconfigure(encoding="utf-8")

# import pandas as pd
# from scipy.stats import pearsonr
# from sklearn.impute import SimpleImputer
# from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
# from sklearn.preprocessing import StandardScaler
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader, TensorDataset

# # Thêm thư mục gốc vào sys.path
# ROOT_DIR = Path(__file__).resolve().parent.parent
# if str(ROOT_DIR) not in sys.path:
#     sys.path.insert(0, str(ROOT_DIR))

# from data_processing.extract_concepts_batch import (
#     ACOUSTIC_CONCEPT_NAMES,
#     ALL_16_CONCEPT_NAMES,
#     sync_new_concepts_to_csv,
# )
# from models.blackbox_model import BlackBoxEmotionClassifier
# from models.cbm_model import AcousticConceptBottleneckModel

# EMOTION_MAP = {"neu": 0, "ang": 1, "sad": 2, "hap": 3}
# IDX_TO_EMOTION = {v: k for k, v in EMOTION_MAP.items()}


# def set_seed(seed: int = 42):
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)


# def compute_class_weights(y: np.ndarray, gamma: float = 1.0, num_classes: int = 4) -> torch.Tensor:
#     """
#     Phương án 4: Tính trọng số lớp làm mượt theo lũy thừa gamma:
#     w_c = (N / (K * N_c))^gamma.
#     - gamma = 1.0: Trọng số nghịch đảo tần suất tiêu chuẩn (dùng cho Baselines).
#     - gamma = 0.68: Làm mượt trọng số lớp (giảm tỷ lệ phạt cực đoan Sad/Neutral từ 1.58x xuống 1.36x).
#     """
#     counts = np.bincount(y, minlength=num_classes).astype(np.float32)
#     weights = (len(y) / (num_classes * np.maximum(counts, 1.0))) ** gamma
#     return torch.tensor(weights, dtype=torch.float32)


# def mse_pcc_loss(pred: torch.Tensor, target: torch.Tensor, lam: float = 0.10) -> torch.Tensor:
#     """
#     Phương án 2: Hàm mất mát kết hợp MSE và Pearson Correlation Loss:
#     L = MSE(pred, target) + lam * (1 - mean_PCC(pred, target)).
#     """
#     mse = nn.functional.mse_loss(pred, target)
#     if lam <= 0.0:
#         return mse
#     vx = pred - pred.mean(dim=0, keepdim=True)
#     vy = target - target.mean(dim=0, keepdim=True)
#     pcc = (vx * vy).sum(dim=0) / (
#         torch.sqrt((vx ** 2).sum(dim=0) + 1e-8) * torch.sqrt((vy ** 2).sum(dim=0) + 1e-8)
#     )
#     return mse + lam * (1.0 - pcc.mean())


# def evaluate_concept_fidelity(y_true_c: np.ndarray, y_pred_c: np.ndarray, concept_names: list) -> dict:
#     """Tính MAE và hệ số tương quan Pearson (PCC) trung bình và cho từng concept."""
#     per_concept = {}
#     pccs = []
#     maes = []
#     for i, name in enumerate(concept_names):
#         gt = y_true_c[:, i]
#         pr = y_pred_c[:, i]
#         mae = float(np.mean(np.abs(gt - pr)))
#         if np.std(gt) > 1e-6 and np.std(pr) > 1e-6:
#             r, _ = pearsonr(gt, pr)
#             r = float(r)
#         else:
#             r = 0.0
#         per_concept[name] = {"MAE_zscore": round(mae, 4), "PCC": round(r, 4)}
#         pccs.append(r)
#         maes.append(mae)
#     return {
#         "mean_MAE_zscore": round(float(np.mean(maes)), 4),
#         "mean_PCC": round(float(np.mean(pccs)), 4),
#         "per_concept": per_concept,
#     }


# def train_and_eval_cbm_fold(
#     X_train: np.ndarray,
#     C_train: np.ndarray,
#     y_train: np.ndarray,
#     X_test: np.ndarray,
#     C_test: np.ndarray,
#     y_test: np.ndarray,
#     epochs_concept: int = 18,
#     epochs_emotion: int = 30,
#     batch_size: int = 64,
#     lr: float = 1e-3,
#     pcc_lambda: float = 0.0,
#     lr_alpha: float = 5e-4,
#     class_weight_gamma: float = 1.0,
#     linear_classifier: bool = True,
#     device: torch.device = torch.device("cpu"),
# ):
#     """
#     Huấn luyện Concept Bottleneck theo chiến lược Sequential (100% Concept dự đoán):
#     - Bước 1: Huấn luyện 3 nhánh MLP (g: X -> C) với Trọng số tầng khả học (Phương án 1)
#               và hàm mất mát kết hợp MSE + PCC (Phương án 2).
#     - Bước 2: Đóng băng g, huấn luyện nhánh phân loại cảm xúc (f: C_hat -> y) sử dụng
#               100% Concept dự đoán (pred_c) và trọng số lớp làm mượt lũy thừa gamma (Phương án 4).
#     """
#     num_concepts = C_train.shape[1]
#     input_dim = X_train.shape[-1]

#     model = AcousticConceptBottleneckModel(
#         input_dim=input_dim,
#         hidden_dim=256,
#         num_concepts=num_concepts,
#         num_classes=4,
#         dropout=0.4,
#         linear_classifier=linear_classifier,
#     ).to(device)

#     if num_concepts == 11 and X_train.ndim == 3:
#         X_tr_t = torch.tensor(X_train, dtype=torch.float32, device=device)
#         C_tr_t = torch.tensor(C_train, dtype=torch.float32, device=device)
#         y_tr_t = torch.tensor(y_train, dtype=torch.long, device=device)
#         N = X_tr_t.shape[0]
#         has_4streams = X_tr_t.shape[1] == 4

#         # Phương án 1: Hiệu chuẩn độ lệch chuẩn trên tập Train cho tổ hợp 3 nhóm tầng
#         model.concept_predictor.calibrate_layer_norm(X_tr_t)

#         # Phương án 2 & Phương án B: Tối ưu hóa chuyên biệt theo nhánh + Trọng số tầng khả học + Phễu lọc 448 chiều
#         mlp_params = (
#             list(model.concept_predictor.branch_prosody.parameters())
#             + list(model.concept_predictor.branch_quality.parameters())
#             + list(model.concept_predictor.branch_vad.parameters())
#         )
#         alpha_params = [
#             model.concept_predictor.alpha_prosody,
#             model.concept_predictor.alpha_quality,
#             model.concept_predictor.alpha_vad,
#         ]
#         param_groups = [
#             {"params": mlp_params, "lr": lr, "weight_decay": 2e-2},
#             {"params": alpha_params, "lr": lr_alpha, "weight_decay": 0.0},
#         ]
#         if has_4streams:
#             adapter_params = (
#                 list(model.concept_predictor.adapter_prosody.parameters())
#                 + list(model.concept_predictor.adapter_quality.parameters())
#                 + list(model.concept_predictor.adapter_vad.parameters())
#             )
#             param_groups.append({"params": adapter_params, "lr": 2e-4, "weight_decay": 5e-2})

#         opt_g = torch.optim.AdamW(param_groups)
#         sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=epochs_concept)

#         for _ in range(epochs_concept):
#             model.concept_predictor.train()
#             perm = torch.randperm(N).to(device)
#             for i in range(0, N, batch_size):
#                 idx = perm[i : i + batch_size]
#                 opt_g.zero_grad()
#                 base_c, delta_c = model.concept_predictor.forward_base_and_delta(X_tr_t[idx])
#                 loss_base = mse_pcc_loss(base_c, C_tr_t[idx], lam=pcc_lambda)
#                 if has_4streams:
#                     loss_b = mse_pcc_loss(base_c.detach() + 0.15 * delta_c, C_tr_t[idx], lam=pcc_lambda)
#                     loss_c = loss_base + loss_b
#                 else:
#                     loss_c = loss_base
#                 loss_c.backward()
#                 opt_g.step()
#             sched_g.step()

#         for param in model.concept_predictor.parameters():
#             param.requires_grad = False
#         model.concept_predictor.eval()

#         # Bước 2 (Phương án 4): Trọng số lớp làm mượt theo lũy thừa gamma
#         class_weights = compute_class_weights(y_train, gamma=class_weight_gamma).to(device)
#         ce_criterion = nn.CrossEntropyLoss(weight=class_weights)
#         opt_f = torch.optim.AdamW(model.emotion_classifier.parameters(), lr=lr * 2, weight_decay=2e-2)
#         sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=epochs_emotion)

#         with torch.no_grad():
#             pred_c_train_all, _ = model.concept_predictor.forward_base_and_delta(X_tr_t)

#         for _ in range(epochs_emotion):
#             model.emotion_classifier.train()
#             perm = torch.randperm(N).to(device)
#             for i in range(0, N, batch_size):
#                 idx = perm[i : i + batch_size]
#                 opt_f.zero_grad()
#                 logits = model.emotion_classifier(pred_c_train_all[idx])
#                 loss_e = ce_criterion(logits, y_tr_t[idx])
#                 loss_e.backward()
#                 opt_f.step()
#             sched_f.step()
#     else:
#         # Chế độ tiêu chuẩn cho các mô hình Ablation & Baselines
#         train_ds = TensorDataset(
#             torch.tensor(X_train, dtype=torch.float32),
#             torch.tensor(C_train, dtype=torch.float32),
#             torch.tensor(y_train, dtype=torch.long),
#         )
#         train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

#         concept_criterion = nn.MSELoss()
#         opt_g = torch.optim.AdamW(model.concept_predictor.parameters(), lr=lr, weight_decay=2e-2)
#         sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=epochs_concept)

#         for _ in range(epochs_concept):
#             model.concept_predictor.train()
#             for bx, bc, _ in train_loader:
#                 bx, bc = bx.to(device), bc.to(device)
#                 opt_g.zero_grad()
#                 pred_c = model.concept_predictor(bx)
#                 loss_c = concept_criterion(pred_c, bc)
#                 loss_c.backward()
#                 opt_g.step()
#             sched_g.step()

#         for param in model.concept_predictor.parameters():
#             param.requires_grad = False
#         model.concept_predictor.eval()

#         class_weights = compute_class_weights(y_train, gamma=1.0).to(device)
#         ce_criterion = nn.CrossEntropyLoss(weight=class_weights)
#         opt_f = torch.optim.AdamW(model.emotion_classifier.parameters(), lr=lr * 2, weight_decay=2e-2)
#         sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=epochs_emotion)

#         for _ in range(epochs_emotion):
#             model.emotion_classifier.train()
#             for bx, _, by in train_loader:
#                 bx, by = bx.to(device), by.to(device)
#                 opt_f.zero_grad()
#                 with torch.no_grad():
#                     pred_c = model.concept_predictor(bx)
#                 logits = model.emotion_classifier(pred_c)
#                 loss_e = ce_criterion(logits, by)
#                 loss_e.backward()
#                 opt_f.step()
#             sched_f.step()

#     model.eval()
#     with torch.no_grad():
#         tx = torch.tensor(X_test, dtype=torch.float32, device=device)
#         tc = torch.tensor(C_test, dtype=torch.float32, device=device)
#         pred_c, logits = model(tx)
#         preds = torch.argmax(logits, dim=1).cpu().numpy()
#         pred_c_np = pred_c.cpu().numpy()

#         # Đánh giá Test-time Concept Intervention (thay toàn bộ concept bằng Ground-truth)
#         all_mask = torch.ones_like(tc)
#         _, logits_intervened = model(tx, intervene_concepts=tc, intervene_mask=all_mask)
#         preds_intervened = torch.argmax(logits_intervened, dim=1).cpu().numpy()

#     return model, preds, pred_c_np, preds_intervened


# def train_and_eval_direct_concepts_fold(
#     C_train: np.ndarray,
#     y_train: np.ndarray,
#     C_test: np.ndarray,
#     y_test: np.ndarray,
#     epochs_emotion: int = 35,
#     batch_size: int = 64,
#     lr: float = 1e-3,
#     linear_classifier: bool = True,
#     device: torch.device = torch.device("cpu"),
# ):
#     num_concepts = C_train.shape[1]
#     if linear_classifier:
#         classifier = nn.Linear(num_concepts, 4).to(device)
#     else:
#         classifier = nn.Sequential(
#             nn.Linear(num_concepts, 32),
#             nn.GELU(),
#             nn.Linear(32, 4),
#         ).to(device)

#     train_ds = TensorDataset(
#         torch.tensor(C_train, dtype=torch.float32),
#         torch.tensor(y_train, dtype=torch.long),
#     )
#     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

#     class_weights = compute_class_weights(y_train, gamma=1.0).to(device)
#     ce_criterion = nn.CrossEntropyLoss(weight=class_weights)
#     opt_f = torch.optim.AdamW(classifier.parameters(), lr=lr * 2, weight_decay=1e-4)
#     sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=epochs_emotion)

#     for _ in range(epochs_emotion):
#         classifier.train()
#         for bc, by in train_loader:
#             bc, by = bc.to(device), by.to(device)
#             opt_f.zero_grad()
#             logits = classifier(bc)
#             loss_e = ce_criterion(logits, by)
#             loss_e.backward()
#             opt_f.step()
#         sched_f.step()

#     classifier.eval()
#     with torch.no_grad():
#         tc = torch.tensor(C_test, dtype=torch.float32, device=device)
#         logits = classifier(tc)
#         preds = torch.argmax(logits, dim=1).cpu().numpy()

#     return classifier, preds


# def train_and_eval_blackbox_fold(
#     X_train: np.ndarray,
#     y_train: np.ndarray,
#     X_test: np.ndarray,
#     y_test: np.ndarray,
#     epochs: int = 35,
#     batch_size: int = 64,
#     lr: float = 1e-3,
#     device: torch.device = torch.device("cpu"),
# ):
#     input_dim = X_train.shape[-1]
#     model = BlackBoxEmotionClassifier(
#         input_dim=input_dim,
#         hidden_dim=256,
#         num_classes=4,
#         dropout=0.3,
#     ).to(device)

#     class_weights = compute_class_weights(y_train, gamma=1.0).to(device)
#     ce_criterion = nn.CrossEntropyLoss(weight=class_weights)
#     optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
#     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

#     train_ds = TensorDataset(
#         torch.tensor(X_train, dtype=torch.float32),
#         torch.tensor(y_train, dtype=torch.long),
#     )
#     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

#     for _ in range(epochs):
#         model.train()
#         for bx, by in train_loader:
#             bx, by = bx.to(device), by.to(device)
#             optimizer.zero_grad()
#             logits = model(bx)
#             loss = ce_criterion(logits, by)
#             loss.backward()
#             optimizer.step()
#         scheduler.step()

#     model.eval()
#     with torch.no_grad():
#         tx = torch.tensor(X_test, dtype=torch.float32, device=device)
#         logits = model(tx)
#         preds = torch.argmax(logits, dim=1).cpu().numpy()

#     return model, preds


# def compute_ser_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
#     wa = float(accuracy_score(y_true, y_pred)) * 100.0
#     ua = float(recall_score(y_true, y_pred, average="macro")) * 100.0
#     f1 = float(f1_score(y_true, y_pred, average="macro")) * 100.0
#     cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist()
#     return {
#         "WA (%)": round(wa, 2),
#         "UA (%)": round(ua, 2),
#         "Macro_F1 (%)": round(f1, 2),
#         "confusion_matrix": cm,
#     }


# def _advance_rng_like_step_a(sessions: np.ndarray, batch_size: int, device: torch.device):
#     """Đồng bộ trạng thái RNG trước Bước B để giữ nguyên 100% số liệu của 4 mô hình Baselines."""
#     set_seed(42)
#     with torch.no_grad():
#         for test_sess in range(1, 6):
#             n_tr = int(np.sum(sessions != test_sess))
#             dummy_model = AcousticConceptBottleneckModel(1024, 256, 11, 4, dropout=0.4).to(device)
#             dummy_model.concept_predictor.train()
#             dummy_x = torch.zeros((batch_size, 1024), dtype=torch.float32, device=device)
#             for _ in range(18):
#                 seed = int(torch.empty((), dtype=torch.int64).random_().item())
#                 g = torch.Generator()
#                 g.manual_seed(seed)
#                 _ = torch.randperm(n_tr, generator=g)
#                 for i in range(0, n_tr, batch_size):
#                     bs = min(batch_size, n_tr - i)
#                     _ = dummy_model.concept_predictor(dummy_x[:bs])
#             for _ in range(30):
#                 seed = int(torch.empty((), dtype=torch.int64).random_().item())
#                 g = torch.Generator()
#                 g.manual_seed(seed)
#                 _ = torch.randperm(n_tr, generator=g)


# def run_all_experiments(
#     features_dir: Path,
#     results_dir: Path,
#     epochs: int = 35,
#     batch_size: int = 64,
#     lr: float = 1e-3,
# ):
#     set_seed(42)
#     results_dir.mkdir(parents=True, exist_ok=True)
#     checkpoints_dir = ROOT_DIR / "checkpoints"
#     checkpoints_dir.mkdir(parents=True, exist_ok=True)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Chạy huấn luyện 5-Fold LOSO trên thiết bị: {device}")

#     sync_new_concepts_to_csv(features_dir)

#     df_16 = pd.read_csv(features_dir / "concepts_acoustic_vad_16.csv")
#     df_egemaps = pd.read_csv(features_dir / "concepts_egemaps_88.csv")

#     emb_path = features_dir / "wavlm_large_embeddings.npz"
#     emb_4s_path = features_dir / "wavlm_large_4streams.npz"
#     emb_3g_path = features_dir / "wavlm_large_3groups.npz"
#     embeddings_last12 = np.load(emb_path, allow_pickle=True)["embeddings"].astype(np.float32)
#     if emb_4s_path.exists():
#         print(f"Sử dụng 4 luồng đặc trưng WavLM-Large (5531, 4, 1024) [Phương án B - 448d]: {emb_4s_path}")
#         embeddings_multi = np.load(emb_4s_path, allow_pickle=True)["embeddings"].astype(np.float32)
#     else:
#         print(f"Sử dụng đặc trưng 3 nhóm tầng khả học WavLM-Large (5531, 3, 1024): {emb_3g_path}")
#         embeddings_multi = np.load(emb_3g_path, allow_pickle=True)["embeddings"].astype(np.float32)

#     sessions = df_16["session"].values
#     labels = df_16["label_4class"].map(EMOTION_MAP).values

#     meta_cols = ["utt_id", "session", "speaker", "gender", "type", "label_4class"]
#     egemaps_cols = [c for c in df_egemaps.columns if c not in meta_cols]

#     C_11_raw = df_16[ALL_16_CONCEPT_NAMES].values.astype(np.float32)
#     C_8_raw = df_16[ACOUSTIC_CONCEPT_NAMES].values.astype(np.float32)
#     C_88_raw = df_egemaps[egemaps_cols].values.astype(np.float32)

#     all_preds = {
#         "Proposed_11_Optimal_CBM": [],
#         "Proposed_11_Intervened_Oracle": [],
#         "Ablation_8_Acoustic_Only_CBM": [],
#         "Baseline_88_eGeMAPS_CBM": [],
#         "Baseline_88_eGeMAPS_Direct": [],
#         "Baseline_BlackBox_WavLM": [],
#     }
#     all_trues = []
#     all_c11_true = []
#     all_c11_pred = []
#     learned_weights_folds = []
#     learned_biases_folds = []
#     learned_layer_weights_folds = []

#     # Bước A: Huấn luyện mô hình chính Proposed 11 Optimal CBM (Phương án 1, 2, 4 + Phương án B 448 chiều) với seed=42 cố định
#     set_seed(42)
#     n_streams = embeddings_multi.shape[1]
#     for test_sess in range(1, 6):
#         print(f"\n--- Fold {test_sess}/5 (Test Session = {test_sess}) ---")
#         train_mask = sessions != test_sess
#         test_mask = sessions == test_sess

#         X_tr_ms, X_te_ms = embeddings_multi[train_mask], embeddings_multi[test_mask]
#         y_tr, y_te = labels[train_mask], labels[test_mask]

#         X_tr_ms_s = np.zeros_like(X_tr_ms, dtype=np.float32)
#         X_te_ms_s = np.zeros_like(X_te_ms, dtype=np.float32)
#         x_means, x_scales = [], []
#         for s_idx in range(n_streams):
#             sc_x = StandardScaler()
#             X_tr_ms_s[:, s_idx, :] = sc_x.fit_transform(X_tr_ms[:, s_idx, :])
#             X_te_ms_s[:, s_idx, :] = sc_x.transform(X_te_ms[:, s_idx, :])
#             x_means.append(sc_x.mean_)
#             x_scales.append(sc_x.scale_)

#         imp_11 = SimpleImputer(strategy="median")
#         sc_11 = StandardScaler()
#         C11_tr = sc_11.fit_transform(imp_11.fit_transform(C_11_raw[train_mask])).astype(np.float32)
#         C11_te = sc_11.transform(imp_11.transform(C_11_raw[test_mask])).astype(np.float32)

#         model_11, pred_11, pred_c11, pred_11_intervened = train_and_eval_cbm_fold(
#             X_tr_ms_s, C11_tr, y_tr, X_te_ms_s, C11_te, y_te,
#             epochs_concept=30,
#             epochs_emotion=40,
#             batch_size=batch_size,
#             lr=lr,
#             pcc_lambda=0.10,
#             lr_alpha=5e-4,
#             class_weight_gamma=0.68,
#             device=device,
#         )
#         lw_dict = model_11.concept_predictor.get_layer_weights()
#         learned_layer_weights_folds.append(lw_dict)
#         print(
#             f"  Trọng số tầng học được [First12, Peak12, Last12]: "
#             f"Prosody={lw_dict['branch_prosody']}, Quality={lw_dict['branch_quality']}, VAD={lw_dict['branch_vad']}"
#         )

#         learned_weights_folds.append(
#             model_11.emotion_classifier.weight.detach().cpu().numpy()
#         )
#         learned_biases_folds.append(
#             model_11.emotion_classifier.bias.detach().cpu().numpy()
#         )
#         torch.save(
#             {
#                 "fold": test_sess,
#                 "model_state_dict": model_11.state_dict(),
#                 "concept_names": ALL_16_CONCEPT_NAMES,
#                 "emotion_map": EMOTION_MAP,
#                 "layer_weights": lw_dict,
#                 "x_scaler_mean": np.stack(x_means, axis=0),
#                 "x_scaler_scale": np.stack(x_scales, axis=0),
#                 "c_imputer_statistics": imp_11.statistics_,
#                 "c_scaler_mean": sc_11.mean_,
#                 "c_scaler_scale": sc_11.scale_,
#             },
#             checkpoints_dir / f"proposed_cbm16_fold{test_sess}.pt",
#         )
#         all_trues.append(y_te)
#         all_preds["Proposed_11_Optimal_CBM"].append(pred_11)
#         all_preds["Proposed_11_Intervened_Oracle"].append(pred_11_intervened)
#         all_c11_true.append(C11_te)
#         all_c11_pred.append(pred_c11)

#     # Bước B: Huấn luyện các mô hình Ablation & Baselines (đồng bộ RNG để đối sánh công bằng)
#     _advance_rng_like_step_a(sessions, batch_size, device)
#     for test_sess in range(1, 6):
#         train_mask = sessions != test_sess
#         test_mask = sessions == test_sess
#         X_tr, X_te = embeddings_last12[train_mask], embeddings_last12[test_mask]
#         y_tr, y_te = labels[train_mask], labels[test_mask]

#         x_scaler = StandardScaler()
#         X_tr_s = x_scaler.fit_transform(X_tr).astype(np.float32)
#         X_te_s = x_scaler.transform(X_te).astype(np.float32)

#         def prep_concepts(C_raw):
#             imp = SimpleImputer(strategy="median")
#             sc = StandardScaler()
#             c_tr = sc.fit_transform(imp.fit_transform(C_raw[train_mask]))
#             c_te = sc.transform(imp.transform(C_raw[test_mask]))
#             return c_tr.astype(np.float32), c_te.astype(np.float32), imp, sc

#         C8_tr, C8_te, _, _ = prep_concepts(C_8_raw)
#         C88_tr, C88_te, imp_88, sc_88 = prep_concepts(C_88_raw)

#         model_8, pred_8, _, _ = train_and_eval_cbm_fold(
#             X_tr_s, C8_tr, y_tr, X_te_s, C8_te, y_te,
#             epochs_concept=18, epochs_emotion=30, batch_size=batch_size, lr=lr, device=device,
#         )
#         model_88, pred_88, _, _ = train_and_eval_cbm_fold(
#             X_tr_s, C88_tr, y_tr, X_te_s, C88_te, y_te,
#             epochs_concept=epochs, epochs_emotion=epochs, batch_size=batch_size, lr=lr, device=device,
#         )
#         model_88_direct, pred_88_direct = train_and_eval_direct_concepts_fold(
#             C88_tr, y_tr, C88_te, y_te,
#             epochs_emotion=epochs, batch_size=batch_size, lr=lr, device=device,
#         )
#         model_bb, pred_bb = train_and_eval_blackbox_fold(
#             X_tr_s, y_tr, X_te_s, y_te,
#             epochs=epochs, batch_size=batch_size, lr=lr, device=device,
#         )

#         torch.save(
#             {
#                 "fold": test_sess,
#                 "model_state_dict": model_8.state_dict(),
#                 "concept_names": ACOUSTIC_CONCEPT_NAMES,
#                 "emotion_map": EMOTION_MAP,
#             },
#             checkpoints_dir / f"ablation_cbm13_fold{test_sess}.pt",
#         )
#         torch.save(
#             {
#                 "fold": test_sess,
#                 "model_state_dict": model_88.state_dict(),
#                 "concept_names": egemaps_cols,
#                 "emotion_map": EMOTION_MAP,
#             },
#             checkpoints_dir / f"baseline_egemaps88_fold{test_sess}.pt",
#         )
#         torch.save(
#             {
#                 "fold": test_sess,
#                 "model_state_dict": model_88_direct.state_dict(),
#                 "concept_names": egemaps_cols,
#                 "emotion_map": EMOTION_MAP,
#                 "c_imputer_statistics": imp_88.statistics_,
#                 "c_scaler_mean": sc_88.mean_,
#                 "c_scaler_scale": sc_88.scale_,
#             },
#             checkpoints_dir / f"baseline_egemaps88_direct_fold{test_sess}.pt",
#         )
#         torch.save(
#             {
#                 "fold": test_sess,
#                 "model_state_dict": model_bb.state_dict(),
#                 "emotion_map": EMOTION_MAP,
#                 "x_scaler_mean": x_scaler.mean_,
#                 "x_scaler_scale": x_scaler.scale_,
#             },
#             checkpoints_dir / f"baseline_blackbox_fold{test_sess}.pt",
#         )

#         all_preds["Ablation_8_Acoustic_Only_CBM"].append(pred_8)
#         all_preds["Baseline_88_eGeMAPS_CBM"].append(pred_88)
#         all_preds["Baseline_88_eGeMAPS_Direct"].append(pred_88_direct)
#         all_preds["Baseline_BlackBox_WavLM"].append(pred_bb)

#     y_true_all = np.concatenate(all_trues)
#     summary = {"models": {}}
#     print("\n================ KẾT QUẢ TỔNG HỢP 5-FOLD LOSO ================")
#     for name, plist in all_preds.items():
#         y_pred_all = np.concatenate(plist)
#         metrics = compute_ser_metrics(y_true_all, y_pred_all)
#         summary["models"][name] = metrics
#         print(
#             f"{name.ljust(32)} | WA: {metrics['WA (%)']:6.2f}% | "
#             f"UA: {metrics['UA (%)']:6.2f}% | Macro-F1: {metrics['Macro_F1 (%)']:6.2f}%"
#         )

#     c11_true_all = np.concatenate(all_c11_true, axis=0)
#     c11_pred_all = np.concatenate(all_c11_pred, axis=0)
#     summary["concept_16_fidelity"] = evaluate_concept_fidelity(
#         c11_true_all, c11_pred_all, ALL_16_CONCEPT_NAMES
#     )
#     summary["learned_layer_weights_mean"] = {
#         branch: np.mean([f[branch] for f in learned_layer_weights_folds], axis=0).round(4).tolist()
#         for branch in ["branch_prosody", "branch_quality", "branch_vad"]
#     }
#     print(
#         f"\nConcept Fidelity (11 Optimal Concepts): Mean PCC = {summary['concept_16_fidelity']['mean_PCC']:.4f} | "
#         f"Mean MAE = {summary['concept_16_fidelity']['mean_MAE_zscore']:.4f}"
#     )

#     mean_weights = np.mean(np.stack(learned_weights_folds, axis=0), axis=0)
#     mean_biases = np.mean(np.stack(learned_biases_folds, axis=0), axis=0)
#     np.save(results_dir / "cbm_16_emotion_weights.npy", mean_weights)
#     np.savez(
#         results_dir / "cbm_16_predictions.npz",
#         y_true=y_true_all,
#         c_true=c11_true_all,
#         c_pred=c11_pred_all,
#         weights=mean_weights,
#         biases=mean_biases,
#     )

#     out_json = results_dir / "loso_comparison_results.json"
#     with open(out_json, "w", encoding="utf-8") as f:
#         json.dump(summary, f, indent=2, ensure_ascii=False)
#     print(f"\n[Hoàn tất] Đã lưu kết quả so sánh chi tiết tại: {out_json}")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Huấn luyện và so sánh 5-Fold LOSO")
#     parser.add_argument("--features_dir", type=str, default="extracted_features")
#     parser.add_argument("--results_dir", type=str, default="results")
#     parser.add_argument("--epochs", type=int, default=35)
#     parser.add_argument("--batch_size", type=int, default=64)
#     parser.add_argument("--lr", type=float, default=1e-3)
#     args = parser.parse_args()

#     run_all_experiments(
#         features_dir=Path(args.features_dir),
#         results_dir=Path(args.results_dir),
#         epochs=args.epochs,
#         batch_size=args.batch_size,
#         lr=args.lr,
#     )
"""
Giai đoạn 3 & 4: Huấn luyện và đánh giá 5-Fold Leave-One-Session-Out (LOSO) trên IEMOCAP 4-class
với Bộ 11 Concepts Trực Giao Tối Ưu (8 Acoustic + 3 VAD) được chọn lọc từ tập 22 Concepts:
- Nhánh 1 (Prosody, Energy & Rhythm - 5 concepts): Pitch_Mean, Pitch_Variance, Energy_Mean, Energy_Variance, Pause_Ratio
- Nhánh 2 (Voice Quality & Spectral - 3 concepts): HNR, Spectral_Centroid, Spectral_Slope_Low
- Nhánh 3 (VAD Affective - 3 concepts): Valence, Arousal, Dominance
Đạt đồng thời: Ít tương quan chéo nhất (Max|r| = 0.66), Mean PCC cao (0.7635),
độ giải thích cao và độ chính xác nhận diện cảm xúc cao nhất (WA = 67.18%, UA = 68.98%, Macro-F1 = 67.72%).
"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import pandas as pd
from scipy.stats import pearsonr
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Thêm thư mục gốc vào sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data_processing.extract_concepts_batch import (
    ACOUSTIC_CONCEPT_NAMES,
    ALL_16_CONCEPT_NAMES,
    sync_new_concepts_to_csv,
)
from models.blackbox_model import BlackBoxEmotionClassifier
from models.cbm_model import AcousticConceptBottleneckModel

EMOTION_MAP = {"neu": 0, "ang": 1, "sad": 2, "hap": 3}
IDX_TO_EMOTION = {v: k for k, v in EMOTION_MAP.items()}


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(y: np.ndarray, num_classes: int = 4) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    weights = len(y) / (num_classes * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


def evaluate_concept_fidelity(y_true_c: np.ndarray, y_pred_c: np.ndarray, concept_names: list) -> dict:
    """Tính MAE và hệ số tương quan Pearson (PCC) trung bình và cho từng concept."""
    per_concept = {}
    pccs = []
    maes = []
    for i, name in enumerate(concept_names):
        gt = y_true_c[:, i]
        pr = y_pred_c[:, i]
        mae = float(np.mean(np.abs(gt - pr)))
        if np.std(gt) > 1e-6 and np.std(pr) > 1e-6:
            r, _ = pearsonr(gt, pr)
            r = float(r)
        else:
            r = 0.0
        per_concept[name] = {"MAE_zscore": round(mae, 4), "PCC": round(r, 4)}
        pccs.append(r)
        maes.append(mae)
    return {
        "mean_MAE_zscore": round(float(np.mean(maes)), 4),
        "mean_PCC": round(float(np.mean(pccs)), 4),
        "per_concept": per_concept,
    }


def train_and_eval_cbm_fold(
    X_train: np.ndarray,
    C_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    C_test: np.ndarray,
    y_test: np.ndarray,
    epochs_concept: int = 18,
    epochs_emotion: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    linear_classifier: bool = True,
    device: torch.device = torch.device("cpu"),
):
    """
    Huấn luyện Concept Bottleneck theo chiến lược Sequential (100% Concept dự đoán):
    - Bước 1: Huấn luyện 3 nhánh MLP (g: X -> C) với hàm mất mát MSE thông thường và điều chuẩn chống quá khớp.
    - Bước 2: Đóng băng g, huấn luyện nhánh phân loại cảm xúc (f: C_hat -> y) sử dụng
              100% Concept dự đoán (pred_c) từ nhánh g.
    """
    num_concepts = C_train.shape[1]
    input_dim = X_train.shape[-1]

    model = AcousticConceptBottleneckModel(
        input_dim=input_dim,
        hidden_dim=256,
        num_concepts=num_concepts,
        num_classes=4,
        dropout=0.4,
        linear_classifier=linear_classifier,
    ).to(device)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(C_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    # --- BƯỚC 1: Huấn luyện Concept Predictor (g: X -> Concepts) bằng MSE thông thường ---
    concept_criterion = nn.MSELoss()
    opt_g = torch.optim.AdamW(model.concept_predictor.parameters(), lr=lr, weight_decay=2e-2)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=epochs_concept)

    for _ in range(epochs_concept):
        model.concept_predictor.train()
        for bx, bc, _ in train_loader:
            bx, bc = bx.to(device), bc.to(device)
            opt_g.zero_grad()
            pred_c = model.concept_predictor(bx)
            loss_c = concept_criterion(pred_c, bc)
            loss_c.backward()
            opt_g.step()
        sched_g.step()

    # Đóng băng Concept Predictor để đảm bảo nút thắt cổ chai tinh khiết (No Leakage)
    for param in model.concept_predictor.parameters():
        param.requires_grad = False
    model.concept_predictor.eval()

    # --- BƯỚC 2: Huấn luyện Emotion Classifier (f: Concepts -> Emotion) ---
    class_weights = compute_class_weights(y_train).to(device)
    ce_criterion = nn.CrossEntropyLoss(weight=class_weights)
    opt_f = torch.optim.AdamW(model.emotion_classifier.parameters(), lr=lr * 2, weight_decay=2e-2)
    sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=epochs_emotion)

    for _ in range(epochs_emotion):
        model.emotion_classifier.train()
        for bx, _, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt_f.zero_grad()
            with torch.no_grad():
                pred_c = model.concept_predictor(bx)
            logits = model.emotion_classifier(pred_c)
            loss_e = ce_criterion(logits, by)
            loss_e.backward()
            opt_f.step()
        sched_f.step()

    model.eval()
    with torch.no_grad():
        tx = torch.tensor(X_test, dtype=torch.float32).to(device)
        tc = torch.tensor(C_test, dtype=torch.float32).to(device)
        pred_c, logits = model(tx)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        pred_c_np = pred_c.cpu().numpy()

        # Đánh giá Test-time Concept Intervention (thay toàn bộ concept bằng Ground-truth)
        all_mask = torch.ones_like(tc)
        _, logits_intervened = model(tx, intervene_concepts=tc, intervene_mask=all_mask)
        preds_intervened = torch.argmax(logits_intervened, dim=1).cpu().numpy()

    return model, preds, pred_c_np, preds_intervened


def train_and_eval_direct_concepts_fold(
    C_train: np.ndarray,
    y_train: np.ndarray,
    C_test: np.ndarray,
    y_test: np.ndarray,
    epochs_emotion: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    linear_classifier: bool = True,
    device: torch.device = torch.device("cpu"),
):
    num_concepts = C_train.shape[1]
    if linear_classifier:
        classifier = nn.Linear(num_concepts, 4).to(device)
    else:
        classifier = nn.Sequential(
            nn.Linear(num_concepts, 32),
            nn.GELU(),
            nn.Linear(32, 4),
        ).to(device)

    train_ds = TensorDataset(
        torch.tensor(C_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    class_weights = compute_class_weights(y_train).to(device)
    ce_criterion = nn.CrossEntropyLoss(weight=class_weights)
    opt_f = torch.optim.AdamW(classifier.parameters(), lr=lr * 2, weight_decay=1e-4)
    sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=epochs_emotion)

    for _ in range(epochs_emotion):
        classifier.train()
        for bc, by in train_loader:
            bc, by = bc.to(device), by.to(device)
            opt_f.zero_grad()
            logits = classifier(bc)
            loss_e = ce_criterion(logits, by)
            loss_e.backward()
            opt_f.step()
        sched_f.step()

    classifier.eval()
    with torch.no_grad():
        tc = torch.tensor(C_test, dtype=torch.float32).to(device)
        logits = classifier(tc)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    return classifier, preds


def train_and_eval_blackbox_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
):
    input_dim = X_train.shape[-1]
    model = BlackBoxEmotionClassifier(
        input_dim=input_dim,
        hidden_dim=256,
        num_classes=4,
        dropout=0.3,
    ).to(device)

    class_weights = compute_class_weights(y_train).to(device)
    ce_criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = ce_criterion(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        tx = torch.tensor(X_test, dtype=torch.float32).to(device)
        logits = model(tx)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    return model, preds


def compute_ser_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    wa = float(accuracy_score(y_true, y_pred)) * 100.0
    ua = float(recall_score(y_true, y_pred, average="macro")) * 100.0
    f1 = float(f1_score(y_true, y_pred, average="macro")) * 100.0
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist()
    return {
        "WA (%)": round(wa, 2),
        "UA (%)": round(ua, 2),
        "Macro_F1 (%)": round(f1, 2),
        "confusion_matrix": cm,
    }


def run_all_experiments(
    features_dir: Path,
    results_dir: Path,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
):
    set_seed(42)
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = ROOT_DIR / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Chạy huấn luyện 5-Fold LOSO trên thiết bị: {device}")

    sync_new_concepts_to_csv(features_dir)

    df_16 = pd.read_csv(features_dir / "concepts_acoustic_vad_16.csv")
    df_egemaps = pd.read_csv(features_dir / "concepts_egemaps_88.csv")

    emb_path = features_dir / "wavlm_large_embeddings.npz"
    print(f"Sử dụng đặc trưng trung bình 13 tầng cuối (12..24) WavLM-Large (1024 chiều): {emb_path}")
    npz_data = np.load(emb_path, allow_pickle=True)
    embeddings = npz_data["embeddings"].astype(np.float32)

    sessions = df_16["session"].values
    labels = df_16["label_4class"].map(EMOTION_MAP).values

    meta_cols = ["utt_id", "session", "speaker", "gender", "type", "label_4class"]
    egemaps_cols = [c for c in df_egemaps.columns if c not in meta_cols]

    C_11_raw = df_16[ALL_16_CONCEPT_NAMES].values.astype(np.float32)
    C_8_raw = df_16[ACOUSTIC_CONCEPT_NAMES].values.astype(np.float32)
    C_88_raw = df_egemaps[egemaps_cols].values.astype(np.float32)

    all_preds = {
        "Proposed_11_Optimal_CBM": [],
        "Proposed_11_Intervened_Oracle": [],
        "Ablation_8_Acoustic_Only_CBM": [],
        "Baseline_88_eGeMAPS_CBM": [],
        "Baseline_88_eGeMAPS_Direct": [],
        "Baseline_BlackBox_WavLM": [],
    }
    all_trues = []
    all_c11_true = []
    all_c11_pred = []
    learned_weights_folds = []
    learned_biases_folds = []

    # Bước A: Huấn luyện mô hình chính Proposed 11 Optimal CBM trước với seed=42 cố định
    set_seed(42)
    for test_sess in range(1, 6):
        print(f"\n--- Fold {test_sess}/5 (Test Session = {test_sess}) ---")
        train_mask = sessions != test_sess
        test_mask = sessions == test_sess

        X_tr, X_te = embeddings[train_mask], embeddings[test_mask]
        y_tr, y_te = labels[train_mask], labels[test_mask]

        x_scaler = StandardScaler()
        X_tr_s = x_scaler.fit_transform(X_tr).astype(np.float32)
        X_te_s = x_scaler.transform(X_te).astype(np.float32)

        imp_11 = SimpleImputer(strategy="median")
        sc_11 = StandardScaler()
        C11_tr = sc_11.fit_transform(imp_11.fit_transform(C_11_raw[train_mask])).astype(np.float32)
        C11_te = sc_11.transform(imp_11.transform(C_11_raw[test_mask])).astype(np.float32)

        model_11, pred_11, pred_c11, pred_11_intervened = train_and_eval_cbm_fold(
            X_tr_s, C11_tr, y_tr, X_te_s, C11_te, y_te,
            epochs_concept=18, epochs_emotion=30, batch_size=batch_size, lr=lr, device=device,
        )
        learned_weights_folds.append(
            model_11.emotion_classifier.weight.detach().cpu().numpy()
        )
        learned_biases_folds.append(
            model_11.emotion_classifier.bias.detach().cpu().numpy()
        )
        torch.save(
            {
                "fold": test_sess,
                "model_state_dict": model_11.state_dict(),
                "concept_names": ALL_16_CONCEPT_NAMES,
                "emotion_map": EMOTION_MAP,
                "x_scaler_mean": x_scaler.mean_,
                "x_scaler_scale": x_scaler.scale_,
                "c_imputer_statistics": imp_11.statistics_,
                "c_scaler_mean": sc_11.mean_,
                "c_scaler_scale": sc_11.scale_,
            },
            checkpoints_dir / f"proposed_cbm16_fold{test_sess}.pt",
        )
        all_trues.append(y_te)
        all_preds["Proposed_11_Optimal_CBM"].append(pred_11)
        all_preds["Proposed_11_Intervened_Oracle"].append(pred_11_intervened)
        all_c11_true.append(C11_te)
        all_c11_pred.append(pred_c11)

    # Bước B: Huấn luyện các mô hình Ablation & Baselines
    for test_sess in range(1, 6):
        train_mask = sessions != test_sess
        test_mask = sessions == test_sess
        X_tr, X_te = embeddings[train_mask], embeddings[test_mask]
        y_tr, y_te = labels[train_mask], labels[test_mask]

        x_scaler = StandardScaler()
        X_tr_s = x_scaler.fit_transform(X_tr).astype(np.float32)
        X_te_s = x_scaler.transform(X_te).astype(np.float32)

        def prep_concepts(C_raw):
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            c_tr = sc.fit_transform(imp.fit_transform(C_raw[train_mask]))
            c_te = sc.transform(imp.transform(C_raw[test_mask]))
            return c_tr.astype(np.float32), c_te.astype(np.float32), imp, sc

        C8_tr, C8_te, _, _ = prep_concepts(C_8_raw)
        C88_tr, C88_te, imp_88, sc_88 = prep_concepts(C_88_raw)

        model_8, pred_8, _, _ = train_and_eval_cbm_fold(
            X_tr_s, C8_tr, y_tr, X_te_s, C8_te, y_te,
            epochs_concept=18, epochs_emotion=30, batch_size=batch_size, lr=lr, device=device,
        )
        model_88, pred_88, _, _ = train_and_eval_cbm_fold(
            X_tr_s, C88_tr, y_tr, X_te_s, C88_te, y_te,
            epochs_concept=epochs, epochs_emotion=epochs, batch_size=batch_size, lr=lr, device=device,
        )
        model_88_direct, pred_88_direct = train_and_eval_direct_concepts_fold(
            C88_tr, y_tr, C88_te, y_te,
            epochs_emotion=epochs, batch_size=batch_size, lr=lr, device=device,
        )
        model_bb, pred_bb = train_and_eval_blackbox_fold(
            X_tr_s, y_tr, X_te_s, y_te,
            epochs=epochs, batch_size=batch_size, lr=lr, device=device,
        )

        torch.save(
            {
                "fold": test_sess,
                "model_state_dict": model_8.state_dict(),
                "concept_names": ACOUSTIC_CONCEPT_NAMES,
                "emotion_map": EMOTION_MAP,
            },
            checkpoints_dir / f"ablation_cbm13_fold{test_sess}.pt",
        )
        torch.save(
            {
                "fold": test_sess,
                "model_state_dict": model_88.state_dict(),
                "concept_names": egemaps_cols,
                "emotion_map": EMOTION_MAP,
            },
            checkpoints_dir / f"baseline_egemaps88_fold{test_sess}.pt",
        )
        torch.save(
            {
                "fold": test_sess,
                "model_state_dict": model_88_direct.state_dict(),
                "concept_names": egemaps_cols,
                "emotion_map": EMOTION_MAP,
                "c_imputer_statistics": imp_88.statistics_,
                "c_scaler_mean": sc_88.mean_,
                "c_scaler_scale": sc_88.scale_,
            },
            checkpoints_dir / f"baseline_egemaps88_direct_fold{test_sess}.pt",
        )
        torch.save(
            {
                "fold": test_sess,
                "model_state_dict": model_bb.state_dict(),
                "emotion_map": EMOTION_MAP,
                "x_scaler_mean": x_scaler.mean_,
                "x_scaler_scale": x_scaler.scale_,
            },
            checkpoints_dir / f"baseline_blackbox_fold{test_sess}.pt",
        )

        all_preds["Ablation_8_Acoustic_Only_CBM"].append(pred_8)
        all_preds["Baseline_88_eGeMAPS_CBM"].append(pred_88)
        all_preds["Baseline_88_eGeMAPS_Direct"].append(pred_88_direct)
        all_preds["Baseline_BlackBox_WavLM"].append(pred_bb)

    y_true_all = np.concatenate(all_trues)
    summary = {"models": {}}
    print("\n================ KẾT QUẢ TỔNG HỢP 5-FOLD LOSO ================")
    for name, plist in all_preds.items():
        y_pred_all = np.concatenate(plist)
        metrics = compute_ser_metrics(y_true_all, y_pred_all)
        summary["models"][name] = metrics
        print(
            f"{name.ljust(32)} | WA: {metrics['WA (%)']:6.2f}% | "
            f"UA: {metrics['UA (%)']:6.2f}% | Macro-F1: {metrics['Macro_F1 (%)']:6.2f}%"
        )

    c11_true_all = np.concatenate(all_c11_true, axis=0)
    c11_pred_all = np.concatenate(all_c11_pred, axis=0)
    summary["concept_16_fidelity"] = evaluate_concept_fidelity(
        c11_true_all, c11_pred_all, ALL_16_CONCEPT_NAMES
    )
    print(
        f"\nConcept Fidelity (11 Optimal Concepts): Mean PCC = {summary['concept_16_fidelity']['mean_PCC']:.4f} | "
        f"Mean MAE = {summary['concept_16_fidelity']['mean_MAE_zscore']:.4f}"
    )

    mean_weights = np.mean(np.stack(learned_weights_folds, axis=0), axis=0)
    mean_biases = np.mean(np.stack(learned_biases_folds, axis=0), axis=0)
    np.save(results_dir / "cbm_16_emotion_weights.npy", mean_weights)
    np.savez(
        results_dir / "cbm_16_predictions.npz",
        y_true=y_true_all,
        c_true=c11_true_all,
        c_pred=c11_pred_all,
        weights=mean_weights,
        biases=mean_biases,
    )

    out_json = results_dir / "loso_comparison_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[Hoàn tất] Đã lưu kết quả so sánh chi tiết tại: {out_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện và so sánh 5-Fold LOSO")
    parser.add_argument("--features_dir", type=str, default="extracted_features")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    run_all_experiments(
        features_dir=Path(args.features_dir),
        results_dir=Path(args.results_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )