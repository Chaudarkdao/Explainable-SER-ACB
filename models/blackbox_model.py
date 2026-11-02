"""
Kiến trúc Mô hình Đối chứng Black-box (WavLM-Large -> MLP -> 4 Emotions).
Không đi qua tầng Concept Bottleneck, đóng vai trò Upper-bound về độ chính xác thuần túy.
"""

import torch
import torch.nn as nn


class BlackBoxEmotionClassifier(nn.Module):
    """
    Mô hình Black-box:
    Input: Tensor đặc trưng WavLM-Large (B, 1024) hoặc (B, 2, 1024)
    Output: Logits cho 4 lớp cảm xúc (neu, ang, sad, hap)
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 256,
        num_classes: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            # Lấy trung bình 12 tầng sau (x[:, 1, :]) cho Black-box giống bản gốc
            x = x[:, -1, :] if x.shape[1] == 2 else x[:, 12:, :].mean(dim=1)
        return self.net(x)
