"""USB MultiMatch와 같은 독립 MLP classifier ensemble."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MultiMatchMlpHeads(nn.Module):
    """세 독립 MLP head의 학습 logits와 평균 추론 logits를 제공한다."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_classes: int,
        num_heads: int = 3,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("MultiMatch hidden_size must be positive.")
        if num_classes <= 0:
            raise ValueError("MultiMatch num_classes must be positive.")
        if num_heads != 3:
            raise ValueError("MultiMatch requires exactly three classifier heads.")
        self.hidden_size = int(hidden_size)
        self.num_classes = int(num_classes)
        self.num_heads = int(num_heads)
        self.heads = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.GELU(),
                nn.Linear(self.hidden_size, self.num_classes),
            )
            for _ in range(self.num_heads)
        )

    @property
    def in_features(self) -> int:
        return self.hidden_size

    @property
    def out_features(self) -> int:
        return self.num_classes

    @property
    def weight(self) -> Tensor:
        """TextEncoderWithLinearHead dtype 경로용 첫 linear parameter를 노출한다."""

        return self.heads[0][0].weight

    def forward_all(self, features: Tensor) -> Tensor:
        """각 head의 logits를 ``[3, batch, classes]``로 반환한다."""

        return torch.stack([head(features) for head in self.heads], dim=0)

    def forward(self, features: Tensor) -> Tensor:
        """논문 평가 규칙처럼 세 head logits 평균을 반환한다."""

        return self.forward_all(features).mean(dim=0)
