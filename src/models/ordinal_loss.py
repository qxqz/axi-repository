"""Ordinal Loss 구현 — Phase 15용.

Per-sample Masked Soft Ordinal Loss:
    feature별 유효 a/b_progress 클래스만을 대상으로 순위 관계를 학습.
    유효 클래스 수가 1개인 경우 건너뛰어 일반 CE와 동일하게 동작 (graceful degradation).

설계 근거:
    - CORAL (Cao et al., 2020) / SORD (Niu et al., 2016) 변형
    - 전역 180-way 공간 대신 feature별 유효 클래스 subvector에 적용
      → feature당 유효 클래스 수가 1~23개로 극단적으로 달라도 안정적으로 동작
    - 정답 순위 주변에 Gaussian soft-target 적용 → 인접 클래스에도 gradient 전달
    - sigma 파라미터로 ordinal smoothing 강도 조절 가능
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedOrdinalLoss(nn.Module):
    """Per-sample Masked Soft Ordinal Loss.

    각 샘플에 대해 feature_id로 유효한 클래스 집합을 조회하고,
    해당 subvector에만 Gaussian ordinal soft-target cross-entropy를 적용한다.

    유효 클래스가 1개 이하인 샘플은 건너뜀 (ordinal signal 없음).
    유효 클래스가 2개 이상인 샘플에서만 순위 정보를 학습한다.

    Attributes:
        feature_to_valid: feature_id → 정렬된 유효 클래스 id 리스트 (ordinal 순서).
        sigma: Gaussian smoothing 폭. 클수록 인접 클래스 허용 범위 넓어짐.
        reduction: "mean" | "sum" | "none".
    """

    def __init__(
        self,
        feature_to_valid: Dict[int, List[int]],
        sigma: float = 1.5,
        reduction: str = "mean",
    ) -> None:
        """MaskedOrdinalLoss를 초기화한다.

        Args:
            feature_to_valid: feature_id → 유효한 클래스 id 리스트.
                내부적으로 sorted() 처리하여 전역 id 기준 ordinal 순서로 정렬.
            sigma: Gaussian 표준편차 (rank 단위). 기본 1.5.
                - 1.0: rank ±1만 soft target (엄격)
                - 1.5: rank ±1~2에 유의미한 가중치
                - 2.0: rank ±2까지 부드럽게 (기본)
            reduction: 손실 집계 방법.
        """
        super().__init__()
        # 전역 id 기준 정렬하여 proxy ordinal 순서 확보
        self.feature_to_valid: Dict[int, List[int]] = {
            fid: sorted(aids) for fid, aids in feature_to_valid.items()
        }
        self.sigma = sigma
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        feature_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Masked Soft Ordinal Loss를 계산한다.

        Args:
            logits: (B, num_classes) 전역 로짓. -inf 마스킹 포함 가능.
            targets: (B,) 정수 레이블 (전역 클래스 id).
            feature_ids: (B,) 각 샘플의 feature_id (유효 클래스 집합 조회용).

        Returns:
            스칼라 손실값 (유효 샘플 없으면 0.0).
        """
        losses: List[torch.Tensor] = []
        device = logits.device

        for i in range(logits.size(0)):
            fid = feature_ids[i].item()
            valid_ids = self.feature_to_valid.get(fid, [])
            n_valid = len(valid_ids)

            # 유효 클래스가 1개 이하이면 ordinal signal 없음 → 건너뜀
            if n_valid <= 1:
                continue

            target_id = targets[i].item()
            # 정답이 유효 클래스 집합 밖이면 건너뜀 (데이터 정합성 방어)
            if target_id not in valid_ids:
                continue

            # 유효 클래스의 logit subvector 추출
            valid_tensor = torch.tensor(valid_ids, dtype=torch.long, device=device)
            valid_logits = logits[i][valid_tensor]  # (n_valid,)

            # 정답의 유효 클래스 내 순위 (0-based)
            gt_rank = valid_ids.index(target_id)

            # Gaussian ordinal soft-target 생성
            ranks = torch.arange(n_valid, dtype=torch.float32, device=device)
            ordinal_target = torch.exp(
                -0.5 * ((ranks - gt_rank) / self.sigma) ** 2
            )
            ordinal_target = ordinal_target / ordinal_target.sum()  # 정규화

            # Soft cross-entropy: -(ordinal_target * log_softmax(valid_logits))
            log_probs = F.log_softmax(valid_logits, dim=0)
            sample_loss = -(ordinal_target * log_probs).sum()
            losses.append(sample_loss)

        if not losses:
            # 유효 샘플 없으면 gradient 유지 위해 requires_grad=True 반환
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        stacked = torch.stack(losses)
        if self.reduction == "mean":
            return stacked.mean()
        elif self.reduction == "sum":
            return stacked.sum()
        return stacked
