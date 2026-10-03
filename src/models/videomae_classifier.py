"""VideoMAE 기반 계층적 분류 모델 (Phase 17).

SlowFast 백본(Phase 7~16)을 VideoMAE ViT-B로 교체.
계층적 헤드 구조(Head A/B/C), spatial feature, 마스킹 등은 Phase 16과 동일.

VideoMAE 백본:
    - MCG-NJU/videomae-base (ViT-B, 86M 파라미터)
    - self-supervised masked autoencoder pretraining (Kinetics-400)
    - 입력: (B, T=16, 3, 224, 224)
    - 출력: last_hidden_state (B, 1568, 768) → mean pooling → (B, 768)

Phase 17 변경사항:
    - SlowFast(2304-dim) → VideoMAE(768-dim)
    - slow_frames / fast_frames 이중 입력 → frames 단일 입력
    - 헤드 입력 차원: Head A (832-dim), Head B/C (864-dim)
    - spatial_feat(24-dim) 유지

헤드 가중치: Phase 14 체크포인트에서 부분 재사용 가능
    - group_embed, feature_embed, spatial_proj: 차원 동일 → 그대로 로드
    - head_a/b/c 첫 Linear: 입력 차원 불일치 → 부분 복사 ([:, :old_in])
    - head_a/b/c 두 번째 Linear(512→num_classes): 차원 동일 → 그대로 로드
    - backbone 가중치(slow_pathway.*, fast_pathway.*): 이름 불일치 → 무시
"""

import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_VISUAL_DIM = 768  # VideoMAE-base hidden_size


class VideoMAEHierarchicalClassifier(nn.Module):
    """VideoMAE 백본 + 계층적 분류 헤드.

    Phase 17 핵심 모델.

    계층적 분류 순서:
        1. 영상 → VideoMAE 인코딩 → visual_feat (768-dim)
        2. Head A: visual_feat + group_embed → feature_id (59-way)
        3. Head B: visual_feat + feature_embed(soft) → a_progress_id
        4. Head C: visual_feat + feature_embed(soft) → b_progress_id

    SlowFastHierarchicalClassifier와 동일한 공개 인터페이스 유지:
        - forward() 반환 딕셔너리 구조 동일
        - freeze_backbone() / unfreeze_backbone() 유지
        - build_hierarchy_index() 재사용 (slowfast_classifier.py에서 import)

    Args:
        num_groups: (object, place) 그룹 수.
        num_features: feature_id 수 (59).
        num_a_progress: a_progress 최대 수.
        num_b_progress: b_progress 최대 수.
        feature_to_a: feature_id → 유효한 a_progress_id 리스트.
        feature_to_b: feature_id → 유효한 b_progress_id 리스트.
        group_to_features: group_id → 유효한 feature_id 리스트.
        group_embed_dim: group 임베딩 차원 (기본 32).
        feature_embed_dim: feature 임베딩 차원 (기본 64).
        dropout: 드롭아웃 비율.
        leaf_to_negligence: {(feature_id, a_id, b_id): (neg_a, neg_b)} 매핑.
        use_regression_head: neg_a 회귀 헤드 활성화 여부.
        spatial_feat_dim: spatial feature 차원 (기본 24, 0이면 비활성화).
        videomae_model_name: HuggingFace 모델 ID.
    """

    def __init__(
        self,
        num_groups: int,
        num_features: int,
        num_a_progress: int,
        num_b_progress: int,
        feature_to_a: Dict[int, List[int]],
        feature_to_b: Dict[int, List[int]],
        group_to_features: Dict[int, List[int]],
        group_embed_dim: int = 32,
        feature_embed_dim: int = 64,
        dropout: float = 0.3,
        leaf_to_negligence: Optional[Dict] = None,
        use_regression_head: bool = False,
        spatial_feat_dim: int = 0,
        videomae_model_name: str = "MCG-NJU/videomae-base",
    ) -> None:
        super().__init__()

        self.num_groups = num_groups
        self.num_features = num_features
        self.num_a_progress = num_a_progress
        self.num_b_progress = num_b_progress

        # ── VideoMAE 백본 ──────────────────────────────────────────────
        from transformers import VideoMAEModel
        logger.info(f"VideoMAE 백본 로드 중: {videomae_model_name}")
        self.backbone = VideoMAEModel.from_pretrained(videomae_model_name)
        visual_dim = _VISUAL_DIM  # 768

        # ── Spatial Feature Projection (Phase 16 동일) ─────────────────
        self.spatial_feat_dim = spatial_feat_dim
        if spatial_feat_dim > 0:
            self.spatial_proj = nn.Sequential(
                nn.Linear(spatial_feat_dim, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 32),
            )
            spatial_proj_dim = 32
        else:
            self.spatial_proj = None
            spatial_proj_dim = 0

        # ── 임베딩 ────────────────────────────────────────────────────
        self.group_embed = nn.Embedding(num_groups, group_embed_dim)
        self.feature_embed = nn.Embedding(num_features, feature_embed_dim)

        # ── Head A: feature_id 분류 ────────────────────────────────────
        # 입력: 768 + 32(group_embed) + 32(spatial_proj) = 832
        head_a_in = visual_dim + group_embed_dim + spatial_proj_dim
        self.head_a = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_a_in, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_features),
        )

        # ── Head B: a_progress 분류 ────────────────────────────────────
        # 입력: 768 + 64(feature_embed) + 32(spatial_proj) = 864
        head_bc_in = visual_dim + feature_embed_dim + spatial_proj_dim
        self.head_b = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_bc_in, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_a_progress),
        )

        # ── Head C: b_progress 분류 ────────────────────────────────────
        self.head_c = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_bc_in, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_b_progress),
        )

        # ── 마스크 사전 계산 ───────────────────────────────────────────
        self.register_buffer(
            "group_feature_mask",
            self._build_mask(num_groups, num_features, group_to_features),
        )
        self.register_buffer(
            "feature_a_mask",
            self._build_mask(num_features, num_a_progress, feature_to_a),
        )
        self.register_buffer(
            "feature_b_mask",
            self._build_mask(num_features, num_b_progress, feature_to_b),
        )

        # ── Regression Head (선택적) ───────────────────────────────────
        if use_regression_head:
            self.head_reg: Optional[nn.Sequential] = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(head_bc_in, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(256, 1),
            )
        else:
            self.head_reg = None
        self.use_regression_head = use_regression_head

        # ── neg_a_table: soft MAE loss용 ──────────────────────────────
        if leaf_to_negligence is not None:
            table = torch.zeros(num_features, num_a_progress)
            counts = torch.zeros(num_features, num_a_progress)
            for (fid, aid, _bid), (na, _nb) in leaf_to_negligence.items():
                if 0 <= fid < num_features and 0 <= aid < num_a_progress:
                    table[fid, aid] += na
                    counts[fid, aid] += 1
            table[counts > 0] /= counts[counts > 0]
            self.register_buffer("neg_a_table", table)
        else:
            self.register_buffer("neg_a_table", None)

    @staticmethod
    def _build_mask(
        n_rows: int,
        n_cols: int,
        row_to_valid_cols: Dict[int, List[int]],
    ) -> torch.Tensor:
        """유효 인덱스 마스크 텐서 생성."""
        mask = torch.zeros(n_rows, n_cols, dtype=torch.bool)
        for row_id, col_ids in row_to_valid_cols.items():
            for col_id in col_ids:
                if 0 <= col_id < n_cols:
                    mask[row_id, col_id] = True
        return mask

    def encode_visual(self, frames: torch.Tensor) -> torch.Tensor:
        """VideoMAE로 시각 특징을 인코딩한다.

        Args:
            frames: (B, T, 3, H, W) — 16프레임, 224×224 권장.

        Returns:
            (B, 768) 시각 특징 벡터 (last_hidden_state mean pooling).
        """
        # VideoMAE 입력: pixel_values (B, T, C, H, W) — 이미 올바른 형태
        outputs = self.backbone(pixel_values=frames)
        # last_hidden_state: (B, 1568, 768) — 패치 시퀀스 (CLS 토큰 없음)
        # mean pooling으로 전체 시퀀스 요약
        visual_feat = outputs.last_hidden_state.mean(dim=1)  # (B, 768)
        return visual_feat

    def forward(
        self,
        frames: torch.Tensor,
        group_ids: torch.Tensor,
        feature_ids: Optional[torch.Tensor] = None,
        conditioning_mode: str = "soft",
        spatial_feat: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """순전파.

        Args:
            frames: (B, T, 3, H, W) — VideoMAE 입력 (T=16 권장).
            group_ids: (B,) int64 — (object, place) 그룹 id.
            feature_ids: (B,) int64 — GT feature_id.
                "gt_hard" / "topk_sample" 모드에서 사용.
            conditioning_mode: Head B/C conditioning 방식.
                - "soft": feat_probs 가중합 (추론 기본값)
                - "gt_hard": GT feature_id hard lookup (학습 시 사용)
                - "topk_sample": Top-3 중 랜덤 샘플링
            spatial_feat: (B, spatial_feat_dim) — bbox 기반 spatial feature (선택적).

        Returns:
            Phase 16과 동일한 딕셔너리 구조:
                "logits_feature": (B, num_features) — 마스킹 적용 (추론용)
                "logits_a":       (B, num_a_progress) — 마스킹 적용 (추론용)
                "logits_b":       (B, num_b_progress) — 마스킹 적용 (추론용)
                "logits_feature_raw": 마스킹 미적용 (CE loss용)
                "logits_a_raw":   마스킹 미적용 (CE loss용)
                "logits_b_raw":   마스킹 미적용 (CE loss용)
                "feat_probs":     (B, num_features) — softmax (soft MAE loss용)
                "a_probs":        (B, num_a_progress) — softmax
                "conditioning_ids": (B,) — 실제 conditioning에 쓰인 feature_id
        """
        # 시각 특징 인코딩
        visual = self.encode_visual(frames)                         # (B, 768)

        # Spatial feature projection
        if self.spatial_proj is not None and spatial_feat is not None:
            s_proj = self.spatial_proj(spatial_feat)                # (B, 32)
        else:
            s_proj = None

        # ── Head A: feature_id 분류 ────────────────────────────────────
        g_emb = self.group_embed(group_ids)                         # (B, 32)
        head_a_in = [visual, g_emb]
        if s_proj is not None:
            head_a_in.append(s_proj)
        logits_a_head = self.head_a(
            torch.cat(head_a_in, dim=1)
        )                                                           # (B, num_features)

        # group별 유효 feature 마스킹
        g_mask = self.group_feature_mask[group_ids]                 # (B, num_features)
        logits_feature = logits_a_head.masked_fill(~g_mask, -1e9)

        feat_probs = F.softmax(logits_a_head, dim=1)                # (B, num_features)

        # ── Feature Conditioning (mode별 분기) ────────────────────────
        if conditioning_mode == "gt_hard":
            assert feature_ids is not None, "gt_hard 모드는 feature_ids 필수"
            f_emb = self.feature_embed(feature_ids)                 # (B, feature_embed_dim)
            conditioning_ids = feature_ids

        elif conditioning_mode == "topk_sample":
            B = logits_a_head.size(0)
            top3_idx = feat_probs.topk(
                min(3, feat_probs.size(1)), dim=1
            ).indices                                               # (B, 3)
            rand_col = torch.randint(
                top3_idx.size(1), (B,), device=logits_a_head.device
            )
            sampled_ids = top3_idx[
                torch.arange(B, device=logits_a_head.device), rand_col
            ]
            f_emb = self.feature_embed(sampled_ids)
            conditioning_ids = sampled_ids

        else:
            # "soft": feat_probs 가중합 (추론 기본값)
            f_emb = feat_probs @ self.feature_embed.weight          # (B, feature_embed_dim)
            conditioning_ids = logits_feature.argmax(dim=1)

        # ── Head B: a_progress 분류 ───────────────────────────────────
        head_bc_in = [visual, f_emb]
        if s_proj is not None:
            head_bc_in.append(s_proj)
        bc_cat = torch.cat(head_bc_in, dim=1)

        logits_b_head = self.head_b(bc_cat)                         # (B, num_a_progress)

        fa_mask = self.feature_a_mask[conditioning_ids]             # (B, num_a_progress)
        logits_a_progress = logits_b_head.masked_fill(~fa_mask, -1e9)

        # ── Head C: b_progress 분류 ───────────────────────────────────
        logits_c_head = self.head_c(bc_cat)                         # (B, num_b_progress)

        fb_mask = self.feature_b_mask[conditioning_ids]             # (B, num_b_progress)
        logits_b_progress = logits_c_head.masked_fill(~fb_mask, -1e9)

        out = {
            "logits_feature": logits_feature,
            "logits_a": logits_a_progress,
            "logits_b": logits_b_progress,
            "logits_feature_raw": logits_a_head,
            "logits_a_raw": logits_b_head,
            "logits_b_raw": logits_c_head,
            "feat_probs": feat_probs,
            "a_probs": F.softmax(logits_b_head, dim=1),
            "conditioning_ids": conditioning_ids,
        }

        if self.head_reg is not None:
            out["neg_a_pred"] = self.head_reg(bc_cat).squeeze(1)    # (B,)

        return out

    def freeze_backbone(self) -> None:
        """VideoMAE 백본 파라미터를 동결한다 (학습 1단계)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        logger.info("VideoMAE 백본 동결됨")

    def unfreeze_backbone(self) -> None:
        """VideoMAE 백본 파라미터를 해제한다 (학습 2단계)."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("VideoMAE 백본 해제됨")
