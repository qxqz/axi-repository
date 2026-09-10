"""EfficientNet-B2 기반 Leaf 분류 모델.

영상 프레임 시퀀스와 (object_id, place_id) 기반 group_id를 입력받아
해당 그룹 내 leaf index를 분류한다.

아키텍처:
    [16프레임] → EfficientNet-B2 (per-frame) → mean+max pooling
    → group embedding concat → FC → masked softmax → leaf logits
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

logger = logging.getLogger(__name__)

# EfficientNet-B2 feature dim
_EFFICIENTNET_B2_FEAT_DIM = 1408


class LeafClassifier(nn.Module):
    """EfficientNet-B2 + Temporal Pooling + Group-Conditioned Head.

    Attributes:
        backbone: EfficientNet-B2 feature extractor (avgpool 이전까지).
        group_embed: 그룹 ID 임베딩 레이어.
        fc: 최종 분류 FC 레이어.
        group_masks: 그룹별 유효 leaf 마스크 텐서 딕셔너리.
        max_leaves: 최대 leaf 수 (출력 차원).
    """

    def __init__(
        self,
        num_groups: int,
        max_leaves: int,
        group_to_leaves: Dict[int, List[int]],
        group_embed_dim: int = 32,
        dropout: float = 0.3,
        pretrained: bool = True,
    ) -> None:
        """LeafClassifier를 초기화한다.

        Args:
            num_groups: 실제 (object, place) 그룹 수.
            max_leaves: 그룹당 최대 leaf 수 (출력 로짓 차원).
            group_to_leaves: group_id → local_leaf_idx 리스트 딕셔너리.
                유효하지 않은 위치를 -inf 마스킹하는 데 사용.
            group_embed_dim: 그룹 임베딩 차원.
            dropout: FC 레이어 앞 드롭아웃 비율.
            pretrained: ImageNet pretrained 가중치 사용 여부.
        """
        super().__init__()
        self.max_leaves = max_leaves
        self.num_groups = num_groups

        # EfficientNet-B2 backbone (classifier 제거)
        weights = tvm.EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
        effnet = tvm.efficientnet_b2(weights=weights)
        # features + avgpool만 사용 (classifier 제거)
        self.backbone = nn.Sequential(effnet.features, effnet.avgpool)
        # 출력: (batch, 1408, 1, 1) → flatten 후 1408

        # Temporal pooling: mean + max concat → 1408*2
        feat_dim = _EFFICIENTNET_B2_FEAT_DIM * 2

        # 그룹 임베딩
        self.group_embed = nn.Embedding(num_groups, group_embed_dim)

        # 분류 헤드
        in_dim = feat_dim + group_embed_dim
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, max_leaves),
        )

        # 그룹별 유효 leaf 마스크 사전 계산
        # True: 유효한 leaf, False: -inf로 마스킹
        self.register_buffer(
            "group_masks",
            self._build_group_masks(num_groups, max_leaves, group_to_leaves),
        )

    @staticmethod
    def _build_group_masks(
        num_groups: int,
        max_leaves: int,
        group_to_leaves: Dict[int, List[int]],
    ) -> torch.Tensor:
        """그룹별 유효 leaf 마스크 텐서를 생성한다.

        group_to_leaves의 값은 global_leaf_idx 리스트이지만,
        마스크는 local_leaf_idx(0부터 순서대로) 기준으로 구성한다.
        즉 group gid에 N개의 leaf가 있으면 masks[gid, 0:N] = True.

        Args:
            num_groups: 전체 그룹 수.
            max_leaves: 최대 leaf 수.
            group_to_leaves: group_id → global_leaf_idx 리스트.

        Returns:
            (num_groups, max_leaves) bool 텐서.
            True: 해당 local 위치가 유효한 leaf.
        """
        masks = torch.zeros(num_groups, max_leaves, dtype=torch.bool)
        for gid, global_idxs in group_to_leaves.items():
            n_local = len(global_idxs)  # local_idx는 0 ~ n_local-1
            masks[gid, :n_local] = True
        return masks

    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """프레임 시퀀스를 temporal pooling으로 인코딩한다.

        Args:
            frames: (batch, n_frames, 3, H, W) 텐서.

        Returns:
            (batch, feat_dim*2) 텐서 (mean+max pooling concat).
        """
        B, T, C, H, W = frames.shape
        # (B*T, C, H, W)로 reshape해 backbone 통과
        x = frames.view(B * T, C, H, W)
        x = self.backbone(x)        # (B*T, 1408, 1, 1)
        x = x.flatten(1)            # (B*T, 1408)
        x = x.view(B, T, -1)        # (B, T, 1408)

        mean_pool = x.mean(dim=1)   # (B, 1408)
        max_pool = x.max(dim=1).values  # (B, 1408)
        return torch.cat([mean_pool, max_pool], dim=1)  # (B, 2816)

    def forward(
        self,
        frames: torch.Tensor,
        group_ids: torch.Tensor,
    ) -> torch.Tensor:
        """순전파.

        Args:
            frames: (batch, n_frames, 3, H, W) 텐서.
            group_ids: (batch,) int64 텐서.

        Returns:
            (batch, max_leaves) 로짓 텐서.
            유효하지 않은 leaf 위치는 -1e9로 마스킹됨.
        """
        # 프레임 인코딩
        visual_feat = self.encode_frames(frames)    # (B, 2816)

        # 그룹 임베딩
        group_feat = self.group_embed(group_ids)    # (B, 32)

        # 분류 헤드
        combined = torch.cat([visual_feat, group_feat], dim=1)
        logits = self.head(combined)                # (B, max_leaves)

        # 유효하지 않은 leaf 마스킹
        masks = self.group_masks[group_ids]         # (B, max_leaves)
        logits = logits.masked_fill(~masks, -1e9)

        return logits

    def freeze_backbone(self) -> None:
        """backbone 파라미터를 동결한다 (Phase 1 학습용)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        logger.info("Backbone frozen")

    def unfreeze_backbone(self) -> None:
        """backbone 파라미터를 해제한다 (Phase 2 학습용)."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("Backbone unfrozen")
