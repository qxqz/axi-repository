"""Phase 32: Frozen backbone feature extractor + 계층적 분류 헤드.

지원 backbone:
    - "videomae-large": MCG-NJU/videomae-large (ViT-L, 304M, 1024-dim)
    - "xclip-base": microsoft/xclip-base-patch16 (ViT-B + temporal, 768-dim)

backbone은 항상 frozen 상태로 사용 (feature extractor only).
헤드 구조는 videomae_classifier.py (Phase 17)과 동일.
"""

import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# backbone별 출력 차원
_BACKBONE_DIM = {
    "videomae-large": 1024,
    "xclip-base": 768,
}

_BACKBONE_HF_ID = {
    "videomae-large": "MCG-NJU/videomae-large",
    "xclip-base": "microsoft/xclip-base-patch16",
}

# backbone별 권장 프레임 수
_BACKBONE_NUM_FRAMES = {
    "videomae-large": 16,
    "xclip-base": 8,
}


def _load_backbone(backbone_name: str) -> nn.Module:
    """HuggingFace에서 backbone 모델을 로드한다."""
    hf_id = _BACKBONE_HF_ID[backbone_name]
    logger.info(f"Backbone 로드 중: {hf_id}")

    if backbone_name == "videomae-large":
        from transformers import VideoMAEModel
        return VideoMAEModel.from_pretrained(hf_id)

    elif backbone_name == "xclip-base":
        # XCLIPModel 전체를 로드 (vision + temporal attention)
        # XCLIPVisionModel만 쓰면 temporal 정보 없음
        from transformers import XCLIPModel
        return XCLIPModel.from_pretrained(hf_id)

    raise ValueError(f"지원하지 않는 backbone: {backbone_name}")


class FlexibleBackboneClassifier(nn.Module):
    """Frozen backbone + 계층적 분류 헤드.

    videomae_classifier.py의 VideoMAEHierarchicalClassifier와 동일한
    forward() 인터페이스를 유지한다.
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
        backbone_name: str = "videomae-large",
        group_embed_dim: int = 32,
        feature_embed_dim: int = 64,
        dropout: float = 0.3,
        leaf_to_negligence: Optional[Dict] = None,
        spatial_feat_dim: int = 0,
    ) -> None:
        super().__init__()

        self.backbone_name = backbone_name
        self.num_groups = num_groups
        self.num_features = num_features
        self.num_a_progress = num_a_progress
        self.num_b_progress = num_b_progress

        # ── Backbone (항상 frozen) ────────────────────────────────────
        self.backbone = _load_backbone(backbone_name)
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

        visual_dim = _BACKBONE_DIM[backbone_name]
        logger.info(f"  visual_dim={visual_dim}, frozen=True")

        # ── Spatial Feature Projection ────────────────────────────────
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

        # ── Head A: feature_id 분류 ───────────────────────────────────
        head_a_in = visual_dim + group_embed_dim + spatial_proj_dim
        self.head_a = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_a_in, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_features),
        )

        # ── Head B: a_progress 분류 ───────────────────────────────────
        head_bc_in = visual_dim + feature_embed_dim + spatial_proj_dim
        self.head_b = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_bc_in, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_a_progress),
        )

        # ── Head C: b_progress 분류 ───────────────────────────────────
        self.head_c = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_bc_in, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_b_progress),
        )

        # ── 마스크 사전 계산 ──────────────────────────────────────────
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

        # ── neg_a_table: soft MAE loss용 ─────────────────────────────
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

        # regression head 미사용
        self.head_reg = None
        self.use_regression_head = False

    @staticmethod
    def _build_mask(
        n_rows: int,
        n_cols: int,
        row_to_valid_cols: Dict[int, List[int]],
    ) -> torch.Tensor:
        mask = torch.zeros(n_rows, n_cols, dtype=torch.bool)
        for row_id, col_ids in row_to_valid_cols.items():
            for col_id in col_ids:
                if 0 <= col_id < n_cols:
                    mask[row_id, col_id] = True
        return mask

    @torch.no_grad()
    def encode_visual(self, frames: torch.Tensor) -> torch.Tensor:
        """Frozen backbone으로 시각 특징 인코딩.

        Args:
            frames: (B, T, 3, H, W)

        Returns:
            (B, visual_dim) 시각 특징 벡터.
        """
        if self.backbone_name == "videomae-large":
            outputs = self.backbone(pixel_values=frames)
            return outputs.last_hidden_state.mean(dim=1)

        elif self.backbone_name == "xclip-base":
            # X-CLIP: pixel_values (B, T, C, H, W) → get_video_features
            # get_video_features는 vision encoder + temporal transformer 거쳐
            # (B, projection_dim) 반환 — 512-dim이 기본
            # 대신 vision_model만 사용하면 768-dim
            B, T, C, H, W = frames.shape
            # 프레임별 인코딩 후 temporal mean pooling
            flat = frames.reshape(B * T, C, H, W)
            vision_out = self.backbone.vision_model(pixel_values=flat)
            # pooler_output: (B*T, 768)
            feat = vision_out.pooler_output.reshape(B, T, -1)
            return feat.mean(dim=1)  # (B, 768)

    def forward(
        self,
        frames: torch.Tensor,
        group_ids: torch.Tensor,
        feature_ids: Optional[torch.Tensor] = None,
        conditioning_mode: str = "soft",
        spatial_feat: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """순전파. VideoMAEHierarchicalClassifier와 동일한 인터페이스."""
        visual = self.encode_visual(frames)

        # Spatial feature projection
        if self.spatial_proj is not None and spatial_feat is not None:
            s_proj = self.spatial_proj(spatial_feat)
        else:
            s_proj = None

        # ── Head A: feature_id 분류 ───────────────────────────────────
        g_emb = self.group_embed(group_ids)
        head_a_in = [visual, g_emb]
        if s_proj is not None:
            head_a_in.append(s_proj)
        logits_a_head = self.head_a(torch.cat(head_a_in, dim=1))

        g_mask = self.group_feature_mask[group_ids]
        logits_feature = logits_a_head.masked_fill(~g_mask, -1e9)
        feat_probs = F.softmax(logits_a_head, dim=1)

        # ── Feature Conditioning ──────────────────────────────────────
        if conditioning_mode == "gt_hard":
            assert feature_ids is not None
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
            f_emb = feat_probs @ self.feature_embed.weight
            conditioning_ids = logits_feature.argmax(dim=1)

        # ── Head B/C ──────────────────────────────────────────────────
        head_bc_in = [visual, f_emb]
        if s_proj is not None:
            head_bc_in.append(s_proj)
        bc_cat = torch.cat(head_bc_in, dim=1)

        logits_b_head = self.head_b(bc_cat)
        fa_mask = self.feature_a_mask[conditioning_ids]
        logits_a_progress = logits_b_head.masked_fill(~fa_mask, -1e9)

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
        """이미 frozen이지만 인터페이스 호환용."""
        pass

    def unfreeze_backbone(self) -> None:
        """Frozen backbone이므로 unfreeze하지 않음. 인터페이스 호환용."""
        logger.info("FlexibleBackboneClassifier: backbone은 항상 frozen 상태")

    def train(self, mode: bool = True):
        """backbone은 항상 eval 모드 유지."""
        super().train(mode)
        self.backbone.eval()
        return self
