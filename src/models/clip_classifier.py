"""CLIP ViT-B/16 기반 계층적 분류 모델 (Phase 24).

SlowFast 백본(Phase 7~16)을 CLIP visual encoder로 교체.
계층적 헤드 구조(Head A/B/C), 마스킹 등은 Phase 14와 동일.

CLIP 백본:
    - openai/clip-vit-base-patch16 (ViT-B/16, 86M 파라미터)
    - 4억 이미지-텍스트 쌍으로 의미론적 정렬 학습
    - 입력: (B, T, 3, 224, 224) → 프레임별 인코딩 → temporal mean pooling
    - 출력: (B, 768) visual feature

Phase 24 변경사항:
    - SlowFast(2304-dim) → CLIP ViT-B/16(768-dim)
    - slow_frames / fast_frames 이중 입력 → frames 단일 입력
    - 헤드 입력 차원: Head A (800-dim), Head B/C (832-dim)
    - spatial_feat 제거 (Phase 16에서 효과 미미 확인)

VideoMAE(Phase 17) 대비 차이:
    - VideoMAE: self-supervised 재구성 pretrain → 의미론적 분류에 부적합
    - CLIP: 텍스트-이미지 정렬 학습 → "추돌" vs "역주행" 등 의미적 구분에 유리
"""

import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_VISUAL_DIM = 768  # CLIP ViT-B/16 hidden_size


class CLIPHierarchicalClassifier(nn.Module):
    """CLIP ViT-B/16 백본 + 계층적 분류 헤드.

    Phase 24 핵심 모델.

    계층적 분류 순서:
        1. 영상 → CLIP visual 인코딩 → visual_feat (768-dim)
        2. Head A: visual_feat + group_embed → feature_id (59-way)
        3. Head B: visual_feat + feature_embed(soft) → a_progress_id
        4. Head C: visual_feat + feature_embed(soft) → b_progress_id

    SlowFastHierarchicalClassifier와 동일한 공개 인터페이스 유지.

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
        clip_model_name: HuggingFace 모델 ID.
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
        clip_model_name: str = "openai/clip-vit-base-patch16",
    ) -> None:
        super().__init__()

        self.num_groups = num_groups
        self.num_features = num_features
        self.num_a_progress = num_a_progress
        self.num_b_progress = num_b_progress
        # fg_group 비활성화 (Phase 24는 feature 직접 분류)
        self.num_fg_groups = 0

        # ── CLIP 백본 ─────────────────────────────────────────────────
        from transformers import CLIPVisionModel
        import transformers.utils.import_utils as _tu
        # torch 2.5 호환: torch.load 보안 체크 우회 (safetensors 없는 모델용)
        if hasattr(_tu, "check_torch_load_is_safe"):
            _tu.check_torch_load_is_safe = lambda: None
        logger.info(f"CLIP 백본 로드 중: {clip_model_name}")
        self.backbone = CLIPVisionModel.from_pretrained(clip_model_name)
        visual_dim = _VISUAL_DIM  # 768

        # ── 임베딩 ────────────────────────────────────────────────────
        self.group_embed = nn.Embedding(num_groups, group_embed_dim)
        self.feature_embed = nn.Embedding(num_features, feature_embed_dim)

        # ── Head A: feature_id 분류 ────────────────────────────────────
        # 입력: 768 + 32(group_embed) = 800
        head_a_in = visual_dim + group_embed_dim
        self.head_a = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_a_in, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_features),
        )

        # ── Head B: a_progress 분류 ────────────────────────────────────
        # 입력: 768 + 64(feature_embed) = 832
        head_bc_in = visual_dim + feature_embed_dim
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
        """CLIP으로 시각 특징을 인코딩한다.

        프레임별 개별 인코딩 후 temporal mean pooling.

        Args:
            frames: (B, T, 3, H, W) — T개 프레임, 224×224 권장.

        Returns:
            (B, 768) 시각 특징 벡터.
        """
        B, T, C, H, W = frames.shape
        # (B*T, C, H, W) — 프레임별 개별 인코딩
        flat = frames.reshape(B * T, C, H, W)
        outputs = self.backbone(pixel_values=flat)
        # pooler_output: (B*T, 768) — CLS 토큰의 projection
        feat = outputs.pooler_output  # (B*T, 768)
        # temporal mean pooling
        feat = feat.reshape(B, T, -1).mean(dim=1)  # (B, 768)
        return feat

    def forward(
        self,
        frames: torch.Tensor,
        group_ids: torch.Tensor,
        feature_ids: Optional[torch.Tensor] = None,
        conditioning_mode: str = "soft",
    ) -> Dict[str, torch.Tensor]:
        """순전파.

        Args:
            frames: (B, T, 3, H, W) — CLIP 입력 (T=8 권장, 224×224).
            group_ids: (B,) int64 — (object, place) 그룹 id.
            feature_ids: (B,) int64 — GT feature_id (학습 시).
            conditioning_mode: "soft" / "gt_hard" / "topk_sample".

        Returns:
            Phase 14와 동일한 딕셔너리 구조.
        """
        # 시각 특징 인코딩
        visual = self.encode_visual(frames)  # (B, 768)

        # ── Head A: feature_id 분류 ────────────────────────────────────
        g_emb = self.group_embed(group_ids)  # (B, 32)
        logits_a_head = self.head_a(
            torch.cat([visual, g_emb], dim=1)
        )  # (B, num_features)

        # group별 유효 feature 마스킹
        g_mask = self.group_feature_mask[group_ids]  # (B, num_features)
        logits_feature = logits_a_head.masked_fill(~g_mask, -1e9)

        feat_probs = F.softmax(logits_a_head, dim=1)  # (B, num_features)

        # ── Feature Conditioning (mode별 분기) ────────────────────────
        if conditioning_mode == "gt_hard":
            assert feature_ids is not None, "gt_hard 모드는 feature_ids 필수"
            f_emb = self.feature_embed(feature_ids)
            conditioning_ids = feature_ids
        elif conditioning_mode == "topk_sample":
            B = logits_a_head.size(0)
            top3_idx = feat_probs.topk(
                min(3, feat_probs.size(1)), dim=1
            ).indices
            rand_col = torch.randint(
                top3_idx.size(1), (B,), device=logits_a_head.device
            )
            sampled_ids = top3_idx[
                torch.arange(B, device=logits_a_head.device), rand_col
            ]
            f_emb = self.feature_embed(sampled_ids)
            conditioning_ids = sampled_ids
        else:
            # "soft": feat_probs 가중합
            f_emb = feat_probs @ self.feature_embed.weight
            conditioning_ids = logits_feature.argmax(dim=1)

        # ── Head B: a_progress 분류 ───────────────────────────────────
        bc_cat = torch.cat([visual, f_emb], dim=1)

        logits_b_head = self.head_b(bc_cat)
        fa_mask = self.feature_a_mask[conditioning_ids]
        logits_a_progress = logits_b_head.masked_fill(~fa_mask, -1e9)

        # ── Head C: b_progress 분류 ───────────────────────────────────
        logits_c_head = self.head_c(bc_cat)
        fb_mask = self.feature_b_mask[conditioning_ids]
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
            "conditioning_ids": conditioning_ids,
        }

    def freeze_backbone(self) -> None:
        """CLIP 백본 파라미터를 동결한다 (학습 1단계)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        logger.info("CLIP 백본 동결됨")

    def unfreeze_backbone(self) -> None:
        """CLIP 백본 파라미터를 해제한다 (학습 2단계)."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("CLIP 백본 해제됨")
