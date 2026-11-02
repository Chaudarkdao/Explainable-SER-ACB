"""
Kiến trúc Mô hình Acoustic-VAD Concept Bottleneck Model (CBM):
WavLM-Large (Trung bình 12 tầng cuối - 1024 chiều)
-> Multi-Branch Group MLP (3 nhánh MLP dự đoán 3 nhóm Concept trực giao: 5 Prosody/Energy + 3 Quality/Spectral + 3 VAD = 11 Concepts)
-> Concept Bottleneck -> Dự đoán Emotion (4 lớp).
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn


class MultiBranchConceptPredictor(nn.Module):
    """
    Mạng Multi-Branch Group MLP nhận đặc trưng trung bình 12 tầng cuối của WavLM-Large (1024 chiều)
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
       (5 Prosody/Energy + 3 Quality/Spectral + 3 VAD) từ trung bình 12 tầng cuối WavLM-Large.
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
