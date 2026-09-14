"""Phase 9: Motion-Aware SlowFast 모델.

SlowFastHierarchicalClassifier를 상속하여 optical flow branch를 추가한다.

추가 구조:
    FlowEncoder: (B, 2, T_flow, H_f, W_f) → (B, flow_dim=128)
        - 경량 3D CNN 3 블록 + AdaptiveAvgPool3d
        - VRAM 추가 사용: ~300MB (batch_size=2 기준)

Fusion 방식 (Late Fusion):
    fused_feat = cat([visual_feat(2304), flow_feat(128)]) = 2432-dim
    → Head A/B/C 입력 dim만 조정, 나머지 구조는 부모 동일

Phase 9-B (depth 추가) 대비:
    use_depth=True 시 DepthEncoder 추가, fused_feat = 2432+64 = 2496-dim
    현재는 use_depth=False 기본값으로 Phase 9-A 전용.
"""

import logging
from copy import deepcopy
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.slowfast_classifier import SlowFastHierarchicalClassifier

logger = logging.getLogger(__name__)

_VISUAL_DIM = 2304  # SlowFast 출력 (Slow 2048 + Fast 256)


def _make_flow_encoder(flow_dim: int = 128) -> nn.Module:
    """경량 3D CNN flow encoder.

    Args:
        flow_dim: 출력 feature 차원.

    입력: (B, 2, T_flow, H_f, W_f)
    출력: (B, flow_dim)
    """
    return nn.Sequential(
        # Block 1: 채널 확장
        nn.Conv3d(2, 32, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm3d(32),
        nn.ReLU(inplace=True),
        # Block 2: 공간 다운샘플
        nn.Conv3d(32, 64, kernel_size=3, stride=(1, 2, 2), padding=1, bias=False),
        nn.BatchNorm3d(64),
        nn.ReLU(inplace=True),
        # Block 3: 시공간 다운샘플
        nn.Conv3d(64, flow_dim, kernel_size=3, stride=(2, 2, 2), padding=1,
                  bias=False),
        nn.BatchNorm3d(flow_dim),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool3d((1, 1, 1)),
    )


def _make_depth_encoder(depth_dim: int = 64) -> nn.Module:
    """경량 2D CNN depth encoder (frame-level 처리 후 temporal mean pool).

    Args:
        depth_dim: 출력 feature 차원.

    입력: (B, T_slow, 1, H_d, W_d)
    출력: (B, depth_dim)
    """
    # frame-level CNN (1채널 입력)
    conv = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(16),
        nn.ReLU(inplace=True),
        nn.Conv2d(16, depth_dim, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(depth_dim),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1)),
    )
    return conv


class MotionAwareSlowFast(SlowFastHierarchicalClassifier):
    """SlowFast + optical flow branch 계층적 분류기 (Phase 9).

    Phase 8 SlowFastHierarchicalClassifier를 상속하여 FlowEncoder branch를 추가한다.
    Head A/B/C의 입력 차원을 fused_dim으로 재구성한다.

    Args:
        use_flow: FlowEncoder branch 활성화 여부.
        use_depth: DepthEncoder branch 활성화 여부 (Phase 9-B용).
        flow_dim: FlowEncoder 출력 차원.
        depth_dim: DepthEncoder 출력 차원.
        **kwargs: SlowFastHierarchicalClassifier 파라미터
                  (num_groups, num_features, num_a_progress, num_b_progress,
                   feature_to_a, feature_to_b, group_to_features,
                   group_embed_dim, feature_embed_dim, dropout, leaf_to_negligence).
    """

    def __init__(
        self,
        use_flow: bool = True,
        use_depth: bool = False,
        flow_dim: int = 128,
        depth_dim: int = 64,
        **kwargs,
    ) -> None:
        # 부모 초기화 (SlowFast backbone + 기존 Head A/B/C 구성)
        super().__init__(**kwargs)

        self.use_flow = use_flow
        self.use_depth = use_depth
        self.flow_dim = flow_dim
        self.depth_dim = depth_dim

        # 추가 branch 차원 계산
        extra_dim = 0
        if use_flow:
            self.flow_encoder = _make_flow_encoder(flow_dim)
            extra_dim += flow_dim
            logger.info(f"FlowEncoder 추가: {flow_dim}-dim")

        if use_depth:
            self._depth_conv = _make_depth_encoder(depth_dim)
            extra_dim += depth_dim
            logger.info(f"DepthEncoder 추가: {depth_dim}-dim")

        # extra_dim이 있으면 Head A/B/C의 입력 dim을 재구성
        if extra_dim > 0:
            self._rebuild_heads(extra_dim, **kwargs)

    def _rebuild_heads(self, extra_dim: int, **kwargs) -> None:
        """Head A/B/C를 fused_dim (visual + extra) 기반으로 재구성.

        부모의 head_a/b/c를 교체한다.
        """
        group_embed_dim = kwargs.get("group_embed_dim", 32)
        feature_embed_dim = kwargs.get("feature_embed_dim", 64)
        dropout = kwargs.get("dropout", 0.3)
        num_features = kwargs.get("num_features", self.num_features)
        num_a_progress = kwargs.get("num_a_progress", self.num_a_progress)
        num_b_progress = kwargs.get("num_b_progress", self.num_b_progress)

        fused_dim = _VISUAL_DIM + extra_dim

        # Head A: (fused_dim + group_embed_dim) → num_features
        head_a_in = fused_dim + group_embed_dim
        self.head_a = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_a_in, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_features),
        )

        # Head B: (fused_dim + feature_embed_dim) → num_a_progress
        head_bc_in = fused_dim + feature_embed_dim
        self.head_b = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_bc_in, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_a_progress),
        )

        # Head C: (fused_dim + feature_embed_dim) → num_b_progress
        self.head_c = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_bc_in, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_b_progress),
        )

        logger.info(
            f"Head 재구성 완료: A_in={head_a_in}, BC_in={head_bc_in}"
        )

    def _encode_flow(self, flow_frames: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Flow frames → flow feature.

        Args:
            flow_frames: (B, T_flow, 2, H_f, W_f) 또는 None.

        Returns:
            (B, flow_dim) 텐서 또는 None.
            flow가 모두 zeros이거나 None이면 zeros 반환 (BN NaN 방지).
        """
        if not self.use_flow or flow_frames is None:
            return None

        # NaN/Inf 클램핑 (float16→float32 변환 시 극단값 방지)
        flow_frames = torch.nan_to_num(flow_frames, nan=0.0, posinf=0.0, neginf=0.0)

        # 전체 zeros인 경우 (flow 파일 없는 샘플) → zeros 반환으로 BN NaN 방지
        if flow_frames.abs().sum() == 0:
            B = flow_frames.size(0)
            return torch.zeros(B, self.flow_dim, device=flow_frames.device)

        # flow 값 클램핑: 극단적 flow 값 제한 (픽셀 단위 ±500 이상은 노이즈)
        flow_frames = flow_frames.clamp(-500.0, 500.0)

        # (B, T_flow, 2, H, W) → (B, 2, T_flow, H, W) for 3D Conv
        flow_in = flow_frames.permute(0, 2, 1, 3, 4)
        feat = self.flow_encoder(flow_in)  # (B, flow_dim, 1, 1, 1)
        return feat.flatten(1)             # (B, flow_dim)

    def _encode_depth(self, depth_frames: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Depth frames → depth feature.

        Args:
            depth_frames: (B, T_slow, 1, H_d, W_d) 또는 None.

        Returns:
            (B, depth_dim) 텐서 또는 None.
        """
        if not self.use_depth or depth_frames is None:
            return None

        B, T, C, H, W = depth_frames.shape
        # frame-level CNN: (B*T, 1, H, W)
        depth_in = depth_frames.view(B * T, C, H, W)
        feat = self._depth_conv(depth_in)   # (B*T, depth_dim, 1, 1)
        feat = feat.flatten(1)              # (B*T, depth_dim)
        feat = feat.view(B, T, -1).mean(dim=1)  # (B, depth_dim)
        return feat

    def encode_visual(
        self,
        slow_frames: torch.Tensor,
        fast_frames: torch.Tensor,
        flow_frames: Optional[torch.Tensor] = None,
        depth_frames: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """SlowFast + flow/depth를 인코딩하여 fused feature를 반환.

        Args:
            slow_frames: (B, T_slow, 3, H, W).
            fast_frames: (B, T_fast, 3, H, W).
            flow_frames: (B, T_flow, 2, H_f, W_f) 또는 None.
            depth_frames: (B, T_slow, 1, H_d, W_d) 또는 None.

        Returns:
            (B, fused_dim) — visual + flow(+depth) 결합 feature.
        """
        # 부모의 encode_visual: (B, 2304)
        visual = super().encode_visual(slow_frames, fast_frames)

        parts = [visual]

        flow_feat = self._encode_flow(flow_frames)
        if flow_feat is not None:
            parts.append(flow_feat)

        depth_feat = self._encode_depth(depth_frames)
        if depth_feat is not None:
            parts.append(depth_feat)

        return torch.cat(parts, dim=1)  # (B, fused_dim)

    def forward(
        self,
        slow_frames: torch.Tensor,
        fast_frames: torch.Tensor,
        group_ids: torch.Tensor,
        feature_ids: Optional[torch.Tensor] = None,  # 하위호환, 미사용
        flow_frames: Optional[torch.Tensor] = None,
        depth_frames: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """순전파.

        SlowFastHierarchicalClassifier.forward와 동일한 구조이나
        encode_visual을 override하여 flow/depth feature를 포함.

        Args:
            slow_frames: (B, T_slow, 3, H, W).
            fast_frames: (B, T_fast, 3, H, W).
            group_ids: (B,) int64.
            feature_ids: 미사용 (하위호환).
            flow_frames: (B, T_flow, 2, H_f, W_f) 또는 None.
            depth_frames: (B, T_slow, 1, H_d, W_d) 또는 None.

        Returns:
            부모와 동일한 dict 구조 (logits_feature, logits_a, logits_b, ...).
        """
        # fused visual feature
        visual = self.encode_visual(slow_frames, fast_frames, flow_frames, depth_frames)

        # ── Head A: feature_id 분류 ────────────────────────────────────
        g_emb = self.group_embed(group_ids)                     # (B, group_embed_dim)
        logits_a_head = self.head_a(
            torch.cat([visual, g_emb], dim=1)
        )                                                        # (B, num_features)

        # group별 유효 feature 마스킹
        g_mask = self.group_feature_mask[group_ids]
        logits_feature = logits_a_head.masked_fill(~g_mask, -1e9)

        # Soft Embedding (teacher forcing 없음)
        feat_probs = F.softmax(logits_a_head, dim=1)            # (B, num_features)
        f_emb = feat_probs @ self.feature_embed.weight          # (B, feature_embed_dim)

        # ── Head B: a_progress 분류 ───────────────────────────────────
        logits_b_head = self.head_b(
            torch.cat([visual, f_emb], dim=1)
        )                                                        # (B, num_a_progress)

        feat_ids_argmax = logits_feature.argmax(dim=1)
        fa_mask = self.feature_a_mask[feat_ids_argmax]
        logits_a_progress = logits_b_head.masked_fill(~fa_mask, -1e9)

        # ── Head C: b_progress 분류 ───────────────────────────────────
        logits_c_head = self.head_c(
            torch.cat([visual, f_emb], dim=1)
        )                                                        # (B, num_b_progress)

        fb_mask = self.feature_b_mask[feat_ids_argmax]
        logits_b_progress = logits_c_head.masked_fill(~fb_mask, -1e9)

        return {
            "logits_feature": logits_feature,
            "logits_a": logits_a_progress,
            "logits_b": logits_b_progress,
            "logits_feature_raw": logits_a_head,
            "logits_a_raw": logits_b_head,
            "logits_b_raw": logits_c_head,
            "feat_probs": feat_probs,
            "a_probs": F.softmax(logits_b_head, dim=1),
        }

    def freeze_backbone(self) -> None:
        """SlowFast backbone만 동결 (flow_encoder는 항상 학습)."""
        super().freeze_backbone()
        # flow_encoder / depth_encoder는 새로 초기화된 레이어이므로 동결 안 함

    def unfreeze_backbone(self) -> None:
        """SlowFast backbone 해제."""
        super().unfreeze_backbone()
