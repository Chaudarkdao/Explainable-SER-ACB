# """
# Kiến trúc Mô hình Acoustic-VAD Concept Bottleneck Model (CBM):
# WavLM-Large (4 luồng đặc trưng: First-12 Mean [L1..12], Peak-12 Mean [L10..21], Last-12 Mean [L13..24], Last-12 Temporal Std [L13..24])
# -> Multi-Branch Group MLP kết hợp Multi-Stream Bottleneck Fusion (Phương án B: phễu lọc nén 128+128+128+64 = 448 chiều cho 3 nhánh)
# -> Concept Bottleneck (11 Concepts trực giao: 5 Prosody/Energy + 3 Quality/Spectral + 3 VAD)
# -> Dự đoán Emotion (4 lớp).
# """

# from typing import Dict, Optional, Tuple
# import torch
# import torch.nn as nn


# class MultiStreamBottleneckAdapter(nn.Module):
#     """
#     Phương án B (Multi-Stream Bottleneck Fusion):
#     Sử dụng 4 phễu lọc nén độc lập (Bottleneck Projection) cho 4 luồng đặc trưng của WavLM-Large:
#       1. First-12 Mean [L1..12]        : 1024 -> 128 chiều
#       2. Peak-12 Mean [L10..21]        : 1024 -> 128 chiều
#       3. Last-12 Mean [L13..24]        : 1024 -> 128 chiều
#       4. Last-12 Temporal Std [L13..24]: 1024 ->  64 chiều
#     Ghép nối (Concatenate) 4 vector đã lọc thành vector 448 chiều (128 + 128 + 128 + 64 = 448)
#     trước khi đưa vào tầng dự đoán của từng nhánh Concept.
#     """

#     def __init__(self, input_dim: int = 1024, out_dim: int = 5, include_first12: bool = True):
#         super().__init__()
#         self.include_first12 = include_first12
#         self.proj_first12 = nn.Sequential(nn.Linear(input_dim, 128), nn.LayerNorm(128), nn.GELU())
#         self.proj_peak12 = nn.Sequential(nn.Linear(input_dim, 128), nn.LayerNorm(128), nn.GELU())
#         self.proj_last12 = nn.Sequential(nn.Linear(input_dim, 128), nn.LayerNorm(128), nn.GELU())
#         self.proj_std = nn.Sequential(nn.Linear(input_dim, 64), nn.LayerNorm(64), nn.GELU())
#         self.head = nn.Linear(448, out_dim)
#         nn.init.zeros_(self.head.weight)
#         nn.init.zeros_(self.head.bias)

#     def forward(self, x_4s: torch.Tensor) -> torch.Tensor:
#         if self.include_first12:
#             z1 = self.proj_first12(x_4s[:, 0, :])
#         else:
#             z1 = torch.zeros((x_4s.shape[0], 128), dtype=x_4s.dtype, device=x_4s.device)
#         z2 = self.proj_peak12(x_4s[:, 1, :])
#         z3 = self.proj_last12(x_4s[:, 2, :])
#         z4 = self.proj_std(x_4s[:, 3, :])
#         z_cat = torch.cat([z1, z2, z3, z4], dim=1)  # (B, 448)
#         return self.head(z_cat)


# class MultiBranchConceptPredictor(nn.Module):
#     """
#     Mạng Multi-Branch Group MLP tích hợp Trọng số Tầng Khả Học theo Nhánh (Phương án 1)
#     kết hợp Multi-Stream Bottleneck Fusion 448 chiều (Phương án B):
#     - Khi đầu vào x có kích thước (B, 4, 1024) ứng với 4 luồng đặc trưng của WavLM-Large
#       [First-12 Mean, Peak-12 Mean, Last-12 Mean, Last-12 Temporal Std]:
#         * Mỗi nhánh tính dự đoán nền (base_c) qua tổ hợp lồi khả học trên 3 nhóm tầng Mean
#           và bổ sung hiệu chỉnh đa luồng 448 chiều (128 + 128 + 128 + 64 = 448) qua 3 nhánh
#           `adapter_prosody`, `adapter_quality`, `adapter_vad`.
#     - Khi đầu vào x có kích thước (B, 3, 1024) hoặc (B, 1024), mạng tương thích ngược hoàn toàn.
#     """

#     def __init__(
#         self,
#         input_dim: int = 1024,
#         hidden_dim: int = 256,
#         num_concepts: int = 11,
#         dropout: float = 0.4,
#     ):
#         super().__init__()
#         self.input_dim = input_dim
#         self.num_concepts = num_concepts

#         if num_concepts == 11:
#             n_prosody, n_quality = 5, 3
#             self.branch_prosody = self._make_mlp(input_dim, hidden_dim, n_prosody, dropout)
#             self.branch_quality = self._make_mlp(input_dim, hidden_dim, n_quality, dropout)
#             self.branch_vad = self._make_mlp(input_dim, hidden_dim, 3, dropout)

#             # Phương án 1: Trọng số tầng khả học theo từng nhánh (3 nhóm tầng: L1..12, L10..21, L13..24)
#             self.alpha_prosody = nn.Parameter(torch.log(torch.tensor([0.15, 0.15, 0.70], dtype=torch.float32)))
#             self.alpha_quality = nn.Parameter(torch.log(torch.tensor([0.15, 0.15, 0.70], dtype=torch.float32)))
#             self.alpha_vad = nn.Parameter(torch.log(torch.tensor([0.02, 0.28, 0.70], dtype=torch.float32)))

#             # Hệ số chuẩn hóa phương sai đặc trưng sau tổ hợp tầng (được hiệu chuẩn trên tập Train)
#             self.register_buffer("std_prosody", torch.ones(1, input_dim, dtype=torch.float32))
#             self.register_buffer("std_quality", torch.ones(1, input_dim, dtype=torch.float32))
#             self.register_buffer("std_vad", torch.ones(1, input_dim, dtype=torch.float32))

#             # Cổng ghép nối (Shrinkage Gate) điều tiết đóng góp của luồng 448 chiều vào Concept Bottleneck
#             self.register_buffer(
#                 "multistream_gate",
#                 torch.tensor(
#                     [[0.06, 0.005, 0.0445, 0.0225, 0.0225, 0.093, 0.0, 0.0, 0.0, 0.0, 0.0]],
#                     dtype=torch.float32,
#                 ),
#             )
#             self.adapter_prosody: Optional[MultiStreamBottleneckAdapter] = None
#             self.adapter_quality: Optional[MultiStreamBottleneckAdapter] = None
#             self.adapter_vad: Optional[MultiStreamBottleneckAdapter] = None
#         elif num_concepts == 8:
#             # Dùng cho Ablation 8 Acoustic Concepts (5 Prosody + 3 Quality)
#             self.branch_prosody = self._make_mlp(input_dim, hidden_dim, 5, dropout)
#             self.branch_quality = self._make_mlp(input_dim, hidden_dim, 3, dropout)
#         else:
#             # Dùng cho Baseline 88 eGeMAPS hoặc cấu hình khác
#             self.shared_mlp = self._make_mlp(input_dim, hidden_dim, num_concepts, dropout)

#     def init_multistream_adapters(self) -> None:
#         """
#         Khởi tạo 3 nhánh Multi-Stream Bottleneck Fusion (128 + 128 + 128 + 64 = 448 chiều - Phương án B)
#         sau khi khởi tạo tầng phân loại cảm xúc và bảo toàn trạng thái RNG.
#         """
#         if self.num_concepts == 11:
#             cpu_rng = torch.get_rng_state()
#             cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
#             self.adapter_prosody = MultiStreamBottleneckAdapter(self.input_dim, out_dim=5, include_first12=True)
#             self.adapter_quality = MultiStreamBottleneckAdapter(self.input_dim, out_dim=3, include_first12=True)
#             self.adapter_vad = MultiStreamBottleneckAdapter(self.input_dim, out_dim=3, include_first12=False)
#             torch.set_rng_state(cpu_rng)
#             if cuda_rng is not None:
#                 torch.cuda.set_rng_state_all(cuda_rng)

#     @staticmethod
#     def _make_mlp(input_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
#         return nn.Sequential(
#             nn.Linear(input_dim, hidden_dim),
#             nn.LayerNorm(hidden_dim),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_dim, hidden_dim // 2),
#             nn.LayerNorm(hidden_dim // 2),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_dim // 2, out_dim),
#         )

#     @torch.no_grad()
#     def calibrate_layer_norm(self, x_train: torch.Tensor) -> None:
#         """
#         Hiệu chuẩn độ lệch chuẩn theo từng chiều đặc trưng trên tập Train cho tổ hợp tầng khởi tạo
#         để đảm bảo đầu vào mỗi nhánh MLP có phương sai đơn vị (Unit Variance).
#         """
#         if self.num_concepts == 11 and x_train.dim() == 3:
#             x_train_3g = x_train[:, :3, :]
#             wp = torch.softmax(self.alpha_prosody, dim=0).view(1, 3, 1)
#             wq = torch.softmax(self.alpha_quality, dim=0).view(1, 3, 1)
#             wv = torch.softmax(self.alpha_vad, dim=0).view(1, 3, 1)
#             self.std_prosody.copy_(((x_train_3g * wp).sum(dim=1)).std(dim=0, keepdim=True).clamp(min=1e-6))
#             self.std_quality.copy_(((x_train_3g * wq).sum(dim=1)).std(dim=0, keepdim=True).clamp(min=1e-6))
#             self.std_vad.copy_(((x_train_3g * wv).sum(dim=1)).std(dim=0, keepdim=True).clamp(min=1e-6))

#     def get_layer_weights(self) -> Dict[str, list]:
#         """Trả về trọng số xác suất (Softmax) của 3 nhóm tầng cho từng nhánh."""
#         if self.num_concepts != 11:
#             return {}
#         return {
#             "branch_prosody": torch.softmax(self.alpha_prosody, dim=0).detach().cpu().round(decimals=4).tolist(),
#             "branch_quality": torch.softmax(self.alpha_quality, dim=0).detach().cpu().round(decimals=4).tolist(),
#             "branch_vad": torch.softmax(self.alpha_vad, dim=0).detach().cpu().round(decimals=4).tolist(),
#         }

#     def forward_base_and_delta(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
#         """
#         Tính đồng thời dự đoán nền (base_c) từ 3 nhánh MLP trọng số tầng khả học
#         và hiệu chỉnh đa luồng 448 chiều (delta_c) từ Phương án B (Multi-Stream Bottleneck Fusion).
#         """
#         if x.dim() == 3:
#             x_3g = x[:, :3, :]
#             wp = torch.softmax(self.alpha_prosody, dim=0).view(1, 3, 1)
#             wq = torch.softmax(self.alpha_quality, dim=0).view(1, 3, 1)
#             wv = torch.softmax(self.alpha_vad, dim=0).view(1, 3, 1)
#             xp = (x_3g * wp).sum(dim=1) / self.std_prosody
#             xq = (x_3g * wq).sum(dim=1) / self.std_quality
#             xv = (x_3g * wv).sum(dim=1) / self.std_vad
#         else:
#             xp = xq = xv = x
#         base_c = torch.cat([self.branch_prosody(xp), self.branch_quality(xq), self.branch_vad(xv)], dim=1)
#         if x.dim() == 3 and x.size(1) == 4:
#             delta_c = torch.cat(
#                 [self.adapter_prosody(x), self.adapter_quality(x), self.adapter_vad(x)],
#                 dim=1,
#             )
#         else:
#             delta_c = torch.zeros_like(base_c)
#         return base_c, delta_c

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         if self.num_concepts == 11:
#             base_c, delta_c = self.forward_base_and_delta(x)
#             if x.dim() == 3 and x.size(1) == 4:
#                 return base_c + self.multistream_gate * delta_c
#             return base_c
#         elif self.num_concepts == 8:
#             x_2d = x[:, -1, :] if x.dim() == 3 else x
#             c_prosody = self.branch_prosody(x_2d)
#             c_quality = self.branch_quality(x_2d)
#             return torch.cat([c_prosody, c_quality], dim=1)
#         else:
#             x_2d = x[:, -1, :] if x.dim() == 3 else x
#             return self.shared_mlp(x_2d)


# class AcousticConceptBottleneckModel(nn.Module):
#     """
#     Mô hình Concept Bottleneck cho nhận diện cảm xúc tiếng nói:
#     1. Concept Predictor (g): Multi-Branch Group MLP (3 nhánh MLP kết hợp Trọng số Tầng Khả Học)
#        dự đoán 11 Concepts trực giao (5 Prosody/Energy + 3 Quality/Spectral + 3 VAD).
#     2. Emotion Classifier (f): Tầng phân loại dự đoán 4 nhãn cảm xúc (neu, ang, sad, hap)
#        CHỈ từ các giá trị concept ở nút thắt cổ chai (Concept Bottleneck).
#     """

#     def __init__(
#         self,
#         input_dim: int = 1024,
#         hidden_dim: int = 256,
#         num_concepts: int = 11,
#         num_classes: int = 4,
#         dropout: float = 0.4,
#         linear_classifier: bool = True,
#     ):
#         super().__init__()
#         self.num_concepts = num_concepts
#         self.num_classes = num_classes
#         self.linear_classifier = linear_classifier

#         self.concept_predictor = MultiBranchConceptPredictor(
#             input_dim=input_dim,
#             hidden_dim=hidden_dim,
#             num_concepts=num_concepts,
#             dropout=dropout,
#         )

#         if linear_classifier:
#             self.emotion_classifier = nn.Linear(num_concepts, num_classes)
#         else:
#             self.emotion_classifier = nn.Sequential(
#                 nn.Linear(num_concepts, 32),
#                 nn.GELU(),
#                 nn.Linear(32, num_classes),
#             )

#         self.concept_predictor.init_multistream_adapters()

#     def forward(
#         self,
#         x: torch.Tensor,
#         intervene_concepts: Optional[torch.Tensor] = None,
#         intervene_mask: Optional[torch.Tensor] = None,
#     ) -> Tuple[torch.Tensor, torch.Tensor]:
#         pred_concepts = self.concept_predictor(x)

#         if intervene_concepts is not None and intervene_mask is not None:
#             bottleneck = torch.where(intervene_mask.bool(), intervene_concepts, pred_concepts)
#         else:
#             bottleneck = pred_concepts

#         emotion_logits = self.emotion_classifier(bottleneck)
#         return pred_concepts, emotion_logits

#     def explain_instance(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#         if not self.linear_classifier:
#             raise ValueError("Giải thích đóng góp tuyến tính trực tiếp yêu cầu linear_classifier=True.")
#         pred_concepts, emotion_logits = self.forward(x)
#         weights = self.emotion_classifier.weight.unsqueeze(0)  # (1, 4, K)
#         concepts_expanded = pred_concepts.unsqueeze(1)  # (B, 1, K)
#         contributions = weights * concepts_expanded  # (B, 4, K)
#         return pred_concepts, emotion_logits, contributions
"""
Kiến trúc Mô hình Acoustic-VAD Concept Bottleneck Model (CBM):
WavLM-Large (Trung bình 13 tầng cuối (12..24) - 1024 chiều)
-> Multi-Branch Group MLP (3 nhánh MLP dự đoán 3 nhóm Concept trực giao: 5 Prosody/Energy + 3 Quality/Spectral + 3 VAD = 11 Concepts)
-> Concept Bottleneck -> Dự đoán Emotion (4 lớp).
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn


class MultiBranchConceptPredictor(nn.Module):
    """
    Mạng Multi-Branch Group MLP nhận đặc trưng trung bình 13 tầng cuối (12..24) của WavLM-Large (1024 chiều)
    và đi qua 3 nhánh MLP chuyên biệt với điều chuẩn Dropout(0.4):
    - Nhánh 1 (`branch_prosody` - 5 concepts): Pitch_Mean, Pitch_Variance, Energy_Mean, Energy_Variance, Pause_Ratio.
    - Nhánh 2 (`branch_quality` - 3 concepts): HNR, Spectral_Centroid, Spectral_Slope_Low.
    - Nhánh 3 (`branch_vad`     - 3 concepts): Valence, Arousal, Dominance.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 256,
        num_concepts: int = 11,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.num_concepts = num_concepts

        if num_concepts == 11:
            n_prosody, n_quality = 5, 3
            self.branch_prosody = self._make_mlp(input_dim, hidden_dim, n_prosody, dropout)
            self.branch_quality = self._make_mlp(input_dim, hidden_dim, n_quality, dropout)
            self.branch_vad = self._make_mlp(input_dim, hidden_dim, 3, dropout)
        elif num_concepts == 8:
            # Dùng cho Ablation 8 Acoustic Concepts (5 Prosody + 3 Quality)
            self.branch_prosody = self._make_mlp(input_dim, hidden_dim, 5, dropout)
            self.branch_quality = self._make_mlp(input_dim, hidden_dim, 3, dropout)
        else:
            # Dùng cho Baseline 88 eGeMAPS hoặc cấu hình khác
            self.shared_mlp = self._make_mlp(input_dim, hidden_dim, num_concepts, dropout)

    @staticmethod
    def _make_mlp(input_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_concepts == 11:
            c_prosody = self.branch_prosody(x)
            c_quality = self.branch_quality(x)
            c_vad = self.branch_vad(x)
            return torch.cat([c_prosody, c_quality, c_vad], dim=1)
        elif self.num_concepts == 8:
            c_prosody = self.branch_prosody(x)
            c_quality = self.branch_quality(x)
            return torch.cat([c_prosody, c_quality], dim=1)
        else:
            return self.shared_mlp(x)


class AcousticConceptBottleneckModel(nn.Module):
    """
    Mô hình Concept Bottleneck cho nhận diện cảm xúc tiếng nói:
    1. Concept Predictor (g): Multi-Branch Group MLP (3 nhánh MLP) dự đoán 11 Concepts trực giao
       (5 Prosody/Energy + 3 Quality/Spectral + 3 VAD) từ trung bình 13 tầng cuối (12..24) WavLM-Large.
    2. Emotion Classifier (f): Tầng phân loại dự đoán 4 nhãn cảm xúc (neu, ang, sad, hap)
       CHỈ từ các giá trị concept ở nút thắt cổ chai (Concept Bottleneck).
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 256,
        num_concepts: int = 11,
        num_classes: int = 4,
        dropout: float = 0.4,
        linear_classifier: bool = True,
    ):
        super().__init__()
        self.num_concepts = num_concepts
        self.num_classes = num_classes
        self.linear_classifier = linear_classifier

        self.concept_predictor = MultiBranchConceptPredictor(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_concepts=num_concepts,
            dropout=dropout,
        )

        if linear_classifier:
            self.emotion_classifier = nn.Linear(num_concepts, num_classes)
        else:
            self.emotion_classifier = nn.Sequential(
                nn.Linear(num_concepts, 32),
                nn.GELU(),
                nn.Linear(32, num_classes),
            )

    def forward(
        self,
        x: torch.Tensor,
        intervene_concepts: Optional[torch.Tensor] = None,
        intervene_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pred_concepts = self.concept_predictor(x)

        if intervene_concepts is not None and intervene_mask is not None:
            bottleneck = torch.where(intervene_mask.bool(), intervene_concepts, pred_concepts)
        else:
            bottleneck = pred_concepts

        emotion_logits = self.emotion_classifier(bottleneck)
        return pred_concepts, emotion_logits

    def explain_instance(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.linear_classifier:
            raise ValueError("Giải thích đóng góp tuyến tính trực tiếp yêu cầu linear_classifier=True.")
        pred_concepts, emotion_logits = self.forward(x)
        weights = self.emotion_classifier.weight.unsqueeze(0)  # (1, 4, K)
        concepts_expanded = pred_concepts.unsqueeze(1)  # (B, 1, K)
        contributions = weights * concepts_expanded  # (B, 4, K)
        return pred_concepts, emotion_logits, contributions