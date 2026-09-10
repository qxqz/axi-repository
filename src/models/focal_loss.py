"""Focal Loss 구현.

클래스 불균형이 심한 분류 문제에서 쉬운 샘플의 기여도를 낮추고
어려운 샘플에 집중하는 손실함수.

참고: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss.

    loss = -alpha * (1 - p_t)^gamma * log(p_t)

    alpha를 register_buffer로 등록해 model.to(device) 시 자동으로 이동됨.

    Attributes:
        gamma: focusing 파라미터. 클수록 어려운 샘플에 더 집중.
        reduction: "mean" | "sum" | "none".
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> None:
        """FocalLoss를 초기화한다.

        Args:
            gamma: focusing 파라미터 (기본 2.0).
            alpha: 클래스별 가중치 (num_classes,) 텐서. None이면 균등 가중치.
            reduction: 손실 집계 방법 ("mean", "sum", "none").
        """
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        # register_buffer: model.to(device) 시 자동으로 디바이스 이동
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Focal Loss를 계산한다.

        Args:
            logits: (batch, num_classes) 로짓 텐서. -inf 마스킹 포함 가능.
            targets: (batch,) 정수 레이블 텐서.

        Returns:
            스칼라 손실값 (reduction="mean" 시).
        """
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        # 정답 클래스의 log_prob, prob 추출
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        # Focal weighting
        focal_weight = (1.0 - pt) ** self.gamma
        loss = -focal_weight * log_pt

        # Alpha weighting (이미 같은 device에 있음)
        if self.alpha is not None:
            at = self.alpha.gather(0, targets)
            loss = at * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def build_focal_loss(items: list, num_classes: int, gamma: float = 2.0) -> FocalLoss:
    """샘플 분포 기반 alpha를 계산해 FocalLoss를 생성한다.

    alpha = 1 / class_frequency (정규화).
    희소 클래스에 높은 가중치를 부여한다.

    Args:
        items: filter_valid_samples() 반환 리스트 (local_leaf_idx 포함).
        num_classes: 전체 클래스 수 (max_leaves_per_group).
        gamma: focusing 파라미터.

    Returns:
        FocalLoss 인스턴스.
    """
    from collections import Counter
    counts = Counter(item["local_leaf_idx"] for item in items)
    total = sum(counts.values())
    alpha = torch.ones(num_classes, dtype=torch.float32)
    for cls, cnt in counts.items():
        alpha[cls] = total / (cnt * num_classes + 1e-6)
    alpha = alpha / alpha.sum() * num_classes  # 정규화
    return FocalLoss(gamma=gamma, alpha=alpha)
