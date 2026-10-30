"""SlowFast 기반 계층적 분류 모델 (Phase 7/8).

계층적 분류 구조:
    1. [Head A] feature_id 분류 (59-way, object+place conditioning)
    2. [Head B] a_progress_id 분류 (feature conditioning, 그룹별 마스킹)
    3. [Head C] b_progress_id 분류 (feature conditioning, 그룹별 마스킹)

SlowFast 백본:
    - Slow pathway: 저FPS(α=8분의 1), 고해상도 → 외관/장면 정보
    - Fast pathway: 고FPS, 저해상도 → 움직임/모션 정보
    - lateral connection으로 두 pathway 융합

Phase 8 변경사항:
    - Teacher Forcing 제거 → Soft Embedding 도입 (train/inference gap 해소)
    - neg_a_table 추가 → Soft MAE loss 지원 (loss↓/MAE↑ 괴리 해소)

CST-S3D 논문 참고:
    - 계층적 헤드 구조 (4→7→16-way)를 우리 hierarchy에 맞게 재설계
    - 상위 예측값을 하위 헤드의 조건부 입력으로 활용
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# SlowFast 설정 (SlowFast-R50 기준 경량화 버전)
_SLOW_CHANNELS = [64, 256, 512, 1024, 2048]  # ResNet-50 기준
_FAST_CHANNELS = [8, 32, 64, 128, 256]        # α=8 비율 (Slow의 1/8)
_LATERAL_DIM = 256  # lateral connection 출력 차원
_FUSED_DIM = _SLOW_CHANNELS[-1] + _FAST_CHANNELS[-1]  # 2048 + 256 = 2304


def _make_slow_pathway() -> nn.Module:
    """Slow pathway: ResNet-50 기반 저FPS 고해상도 인코더."""
    import torchvision.models as tvm

    # ResNet-50 backbone 재활용 (전이학습)
    resnet = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)
    # avgpool + fc 제거 → feature map 출력
    slow = nn.Sequential(
        resnet.conv1,
        resnet.bn1,
        resnet.relu,
        resnet.maxpool,
        resnet.layer1,
        resnet.layer2,
        resnet.layer3,
        resnet.layer4,
        nn.AdaptiveAvgPool2d((1, 1)),
    )
    return slow


def _make_fast_pathway() -> nn.Module:
    """Fast pathway: 경량 3D CNN으로 모션 특징 추출.

    SlowFast 원논문의 Fast pathway를 단순화:
    - 입력: (B, C, T, H, W) 형태의 고FPS 클립
    - 출력: (B, 256) 모션 특징 벡터
    """
    fast = nn.Sequential(
        # Block 1: 시공간 합성곱
        nn.Conv3d(3, 8, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
        nn.BatchNorm3d(8),
        nn.ReLU(inplace=True),
        # Block 2
        nn.Conv3d(8, 32, kernel_size=(3, 3, 3), stride=(1, 2, 2),
                  padding=(1, 1, 1), bias=False),
        nn.BatchNorm3d(32),
        nn.ReLU(inplace=True),
        # Block 3
        nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(2, 2, 2),
                  padding=(1, 1, 1), bias=False),
        nn.BatchNorm3d(64),
        nn.ReLU(inplace=True),
        # Block 4
        nn.Conv3d(64, 128, kernel_size=(3, 3, 3), stride=(2, 2, 2),
                  padding=(1, 1, 1), bias=False),
        nn.BatchNorm3d(128),
        nn.ReLU(inplace=True),
        # Block 5
        nn.Conv3d(128, 256, kernel_size=(3, 3, 3), stride=(2, 2, 2),
                  padding=(1, 1, 1), bias=False),
        nn.BatchNorm3d(256),
        nn.ReLU(inplace=True),
        # Temporal + Spatial pooling
        nn.AdaptiveAvgPool3d((1, 1, 1)),
    )
    return fast


class SlowFastHierarchicalClassifier(nn.Module):
    """SlowFast 백본 + 계층적 분류 헤드.

    Phase 7/8 핵심 모델.

    계층적 분류 순서:
        1. 영상 → SlowFast 인코딩 → visual_feat (2304-dim)
        2. Head A: visual_feat + group_embed → feature_id (59-way)
        3. Head B: visual_feat + feature_embed(soft) → a_progress_id (feature별 마스킹)
        4. Head C: visual_feat + feature_embed(soft) → b_progress_id (feature별 마스킹)

    Phase 8 변경:
        - feature_embed를 hard index lookup 대신 soft embedding으로 교체
          (feat_probs @ embedding.weight) → teacher forcing 없이 end-to-end 학습 가능
        - neg_a_table: (num_features, num_a_progress) — soft MAE loss 계산용

    Args:
        num_groups: (object, place) 그룹 수.
        num_features: feature_id 수 (59).
        num_a_progress: a_progress 최대 수 (159).
        num_b_progress: b_progress 최대 수 (147).
        feature_to_a: feature_id → 유효한 a_progress_id 리스트.
        feature_to_b: feature_id → 유효한 b_progress_id 리스트.
        group_embed_dim: group 임베딩 차원.
        feature_embed_dim: feature 임베딩 차원.
        dropout: 드롭아웃 비율.
        leaf_to_negligence: {(feature_id, a_id, b_id): (neg_a, neg_b)} 매핑.
            None이면 neg_a_table 비활성화 (phase7 호환).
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
        bbox_feat_dim: int = 0,
        traj_seq_dim: int = 0,
        feature_groups: Optional[Dict] = None,
    ) -> None:
        super().__init__()

        self.num_groups = num_groups
        self.num_features = num_features
        self.num_a_progress = num_a_progress
        self.num_b_progress = num_b_progress
        self.feature_groups = feature_groups

        # ── 백본 ──────────────────────────────────────────────────────
        self.slow_pathway = _make_slow_pathway()
        self.fast_pathway = _make_fast_pathway()
        # Slow: 2048, Fast: 256 → concat → 2304
        visual_dim = _FUSED_DIM  # 2304

        # ── Spatial Feature Projection (Phase 16) ─────────────────────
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

        # ── Bbox Feature Projection (Phase 22) ────────────────────────
        self.bbox_feat_dim = bbox_feat_dim
        if bbox_feat_dim > 0:
            self.bbox_proj = nn.Sequential(
                nn.Linear(bbox_feat_dim, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 32),
            )
            bbox_proj_dim = 32
        else:
            self.bbox_proj = None
            bbox_proj_dim = 0

        # ── Trajectory Temporal Encoder (Phase 25) ────────────────────
        self.traj_seq_dim = traj_seq_dim
        if traj_seq_dim > 0:
            from src.models.trajectory_encoder import TrajectoryEncoder, TRAJ_OUT_DIM
            self.traj_encoder = TrajectoryEncoder(
                in_channels=traj_seq_dim, out_dim=TRAJ_OUT_DIM,
            )
            traj_proj_dim = TRAJ_OUT_DIM  # 64
        else:
            self.traj_encoder = None
            traj_proj_dim = 0

        # ── 임베딩 ────────────────────────────────────────────────────
        self.group_embed = nn.Embedding(num_groups, group_embed_dim)
        self.feature_embed = nn.Embedding(num_features, feature_embed_dim)

        # ── Feature Group 설정 (Phase 23) ─────────────────────────────
        if feature_groups is not None:
            self.num_fg_groups = feature_groups["n_groups"]
            # feature_id → fg_group_id 매핑 텐서
            feat_to_fg = torch.zeros(num_features, dtype=torch.long)
            for fid_str, gid in feature_groups["feature_to_group"].items():
                fid = int(fid_str)
                if fid < num_features:
                    feat_to_fg[fid] = int(gid)
            self.register_buffer("feat_to_fg", feat_to_fg)

            # fg_group → feature 변환 행렬 (soft conditioning용)
            # (num_fg_groups, num_features) — 각 그룹 내 feature에 균등 가중치
            fg_to_feat = torch.zeros(self.num_fg_groups, num_features)
            for gid_str, feat_ids in feature_groups["group_to_features"].items():
                gid = int(gid_str)
                valid_fids = [f for f in feat_ids if f < num_features]
                if valid_fids:
                    for fid in valid_fids:
                        fg_to_feat[gid, fid] = 1.0 / len(valid_fids)
            self.register_buffer("fg_to_feat_matrix", fg_to_feat)

            # fg 대표 feature_id
            fg_rep = torch.zeros(self.num_fg_groups, dtype=torch.long)
            for gid_str, fid in feature_groups["fg_representative"].items():
                fg_rep[int(gid_str)] = int(fid)
            self.register_buffer("fg_representative", fg_rep)

            head_a_out = self.num_fg_groups
        else:
            self.num_fg_groups = 0
            head_a_out = num_features

        # ── Head A: feature (또는 fg_group) 분류 ──────────────────────
        head_a_in = visual_dim + group_embed_dim + spatial_proj_dim + bbox_proj_dim + traj_proj_dim
        self.head_a = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_a_in, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, head_a_out),
        )

        # ── Head B: a_progress 분류 ────────────────────────────────────
        head_bc_in = visual_dim + feature_embed_dim + spatial_proj_dim + bbox_proj_dim + traj_proj_dim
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
        if self.num_fg_groups > 0:
            # group별 유효 fg_group 마스크
            group_to_fg: Dict[int, List[int]] = {i: [] for i in range(num_groups)}
            for gid, feat_ids in group_to_features.items():
                for fid in feat_ids:
                    fg_id = int(feat_to_fg[fid].item())
                    if fg_id not in group_to_fg[gid]:
                        group_to_fg[gid].append(fg_id)
            self.register_buffer(
                "group_feature_mask",
                self._build_mask(num_groups, self.num_fg_groups, group_to_fg),
            )
        else:
            # 기존: group별 유효 feature 마스크
            self.register_buffer(
                "group_feature_mask",
                self._build_mask(num_groups, num_features, group_to_features),
            )
        # feature별 유효 a_progress 마스크
        self.register_buffer(
            "feature_a_mask",
            self._build_mask(num_features, num_a_progress, feature_to_a),
        )
        # feature별 유효 b_progress 마스크
        self.register_buffer(
            "feature_b_mask",
            self._build_mask(num_features, num_b_progress, feature_to_b),
        )

        # ── Regression Head (Phase 15 실험 B용, 선택적) ──────────────────
        # neg_a (과실비율 0~100)를 직접 회귀 예측
        # 입력: head_bc_in (visual + feature_embed + spatial_proj)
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

        # ── Head Neg: neg_a 직접 14-class 분류 (Phase 20) ──────────────
        # visual + group_embed → 14개 과실비율 구간 직접 분류
        # feature/a/b progress 의존 없이 독립적으로 예측
        self.neg_a_bins = [0, 10, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]
        self.head_neg = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_a_in, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, len(self.neg_a_bins)),
        )

        # ── neg_a_table: soft MAE loss용 ──────────────────────────────
        # (num_features, num_a_progress) — 셀 값: 해당 (feature, a_progress) 조합의
        # negligence_A 평균. 유효 조합만 채워지고 나머지는 0.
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
        """유효 인덱스 마스크 텐서 생성.

        Args:
            n_rows: 행 수 (예: num_groups).
            n_cols: 열 수 (예: num_features).
            row_to_valid_cols: row_id → 유효한 col_id 리스트.

        Returns:
            (n_rows, n_cols) bool 텐서. True = 유효한 위치.
        """
        mask = torch.zeros(n_rows, n_cols, dtype=torch.bool)
        for row_id, col_ids in row_to_valid_cols.items():
            for col_id in col_ids:
                if 0 <= col_id < n_cols:
                    mask[row_id, col_id] = True
        return mask

    def encode_visual(
        self,
        slow_frames: torch.Tensor,
        fast_frames: torch.Tensor,
    ) -> torch.Tensor:
        """Slow + Fast pathway로 시각 특징을 인코딩한다.

        Args:
            slow_frames: (B, T_slow, 3, H, W) — 저FPS 프레임.
            fast_frames: (B, T_fast, 3, H, W) — 고FPS 프레임.

        Returns:
            (B, 2304) 시각 특징 벡터.
        """
        B, T_slow, C, H, W = slow_frames.shape

        # Slow pathway: 프레임별 처리 후 temporal mean pooling
        slow_in = slow_frames.view(B * T_slow, C, H, W)
        slow_feat = self.slow_pathway(slow_in)          # (B*T, 2048, 1, 1)
        slow_feat = slow_feat.flatten(1)                # (B*T, 2048)
        slow_feat = slow_feat.view(B, T_slow, -1)       # (B, T, 2048)
        slow_feat = slow_feat.mean(dim=1)               # (B, 2048)

        # Fast pathway: 3D CNN으로 시공간 처리
        # (B, T_fast, C, H, W) → (B, C, T_fast, H, W)
        fast_in = fast_frames.permute(0, 2, 1, 3, 4)
        fast_feat = self.fast_pathway(fast_in)          # (B, 256, 1, 1, 1)
        fast_feat = fast_feat.flatten(1)                # (B, 256)

        return torch.cat([slow_feat, fast_feat], dim=1)  # (B, 2304)

    def forward(
        self,
        slow_frames: torch.Tensor,
        fast_frames: torch.Tensor,
        group_ids: torch.Tensor,
        feature_ids: Optional[torch.Tensor] = None,
        conditioning_mode: str = "soft",
        spatial_feat: Optional[torch.Tensor] = None,
        bbox_feat: Optional[torch.Tensor] = None,
        traj_seq: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """순전파.

        conditioning_mode에 따라 Head B/C의 feature conditioning 방식을 결정한다.

        Args:
            slow_frames: (B, T_slow, 3, H, W).
            fast_frames: (B, T_fast, 3, H, W).
            group_ids: (B,) int64 — (object, place) 그룹 id.
            feature_ids: (B,) int64 — GT feature_id.
                "gt_hard" / "topk_sample" 모드에서 사용.
                "soft" 모드 및 추론 시에는 None 가능.
            conditioning_mode: Head B/C conditioning 방식.
                - "soft": feat_probs 가중합 (Phase 8/10 기본, 추론 시 기본값)
                - "gt_hard": GT feature_id hard lookup (학습 시 p=0.8)
                - "topk_sample": Top-3 중 랜덤 샘플링 (학습 시 p=0.2)

        Returns:
            {
                "logits_feature": (B, num_features),      # 마스킹 적용 (추론용)
                "logits_a":       (B, num_a_progress),    # 마스킹 적용 (추론용)
                "logits_b":       (B, num_b_progress),    # 마스킹 적용 (추론용)
                "logits_feature_raw": ...,                # 마스킹 미적용 (CE loss용)
                "logits_a_raw":   ...,
                "logits_b_raw":   ...,
                "feat_probs":     (B, num_features),      # softmax (soft MAE loss용)
                "a_probs":        (B, num_a_progress),    # softmax (soft MAE loss용)
                "conditioning_ids": (B,),                 # 실제 conditioning에 쓰인 feature_id
            }
        """
        # 시각 특징 인코딩
        visual = self.encode_visual(slow_frames, fast_frames)   # (B, 2304)

        # Spatial feature projection (Phase 16)
        if self.spatial_proj is not None and spatial_feat is not None:
            s_proj = self.spatial_proj(spatial_feat)             # (B, 32)
        else:
            s_proj = None

        # Bbox feature projection (Phase 22)
        if self.bbox_proj is not None and bbox_feat is not None:
            b_proj = self.bbox_proj(bbox_feat)                  # (B, 32)
        else:
            b_proj = None

        # Trajectory temporal encoding (Phase 25)
        if self.traj_encoder is not None and traj_seq is not None:
            # traj_seq: (B, T, C) → (B, C, T) for Conv1d
            t_proj = self.traj_encoder(traj_seq.permute(0, 2, 1))  # (B, 64)
        else:
            t_proj = None

        # ── Head A: feature (또는 fg_group) 분류 ──────────────────────
        g_emb = self.group_embed(group_ids)                     # (B, 32)
        head_a_in = [visual, g_emb]
        if s_proj is not None:
            head_a_in.append(s_proj)
        if b_proj is not None:
            head_a_in.append(b_proj)
        if t_proj is not None:
            head_a_in.append(t_proj)
        logits_a_head = self.head_a(
            torch.cat(head_a_in, dim=1)
        )                                                        # (B, head_a_out)

        # group별 유효 마스킹
        g_mask = self.group_feature_mask[group_ids]             # (B, head_a_out)
        logits_feature = logits_a_head.masked_fill(~g_mask, -1e9)

        if self.num_fg_groups > 0:
            # Phase 23: fg_group 모드
            # fg_probs → feat_probs 변환 (Head B/C conditioning용)
            fg_probs = F.softmax(logits_a_head, dim=1)           # (B, num_fg_groups)
            feat_probs = fg_probs @ self.fg_to_feat_matrix       # (B, num_features)
        else:
            feat_probs = F.softmax(logits_a_head, dim=1)         # (B, num_features)

        # ── Feature Conditioning (mode별 분기) ────────────────────────
        if conditioning_mode == "gt_hard":
            # GT feature_id를 직접 embedding lookup
            assert feature_ids is not None, "gt_hard 모드는 feature_ids 필수"
            f_emb = self.feature_embed(feature_ids)             # (B, feature_embed_dim)
            conditioning_ids = feature_ids

        elif conditioning_mode == "topk_sample":
            # Top-3 중 하나를 랜덤 샘플링 (feature_id 공간에서)
            B = logits_a_head.size(0)
            if self.num_fg_groups > 0:
                # fg top-3 → 대표 feature_id로 변환
                top3_fg = fg_probs.topk(
                    min(3, fg_probs.size(1)), dim=1
                ).indices                                        # (B, 3)
                rand_col = torch.randint(
                    top3_fg.size(1), (B,), device=logits_a_head.device
                )
                sampled_fg = top3_fg[torch.arange(B, device=logits_a_head.device), rand_col]
                sampled_ids = self.fg_representative[sampled_fg]
            else:
                top3_idx = feat_probs.topk(
                    min(3, feat_probs.size(1)), dim=1
                ).indices                                        # (B, 3)
                rand_col = torch.randint(
                    top3_idx.size(1), (B,), device=logits_a_head.device
                )
                sampled_ids = top3_idx[torch.arange(B, device=logits_a_head.device), rand_col]
            f_emb = self.feature_embed(sampled_ids)             # (B, feature_embed_dim)
            conditioning_ids = sampled_ids

        else:
            # "soft": feat_probs 가중합 (Phase 8/10 방식, 추론 기본값)
            f_emb = feat_probs @ self.feature_embed.weight      # (B, feature_embed_dim)
            if self.num_fg_groups > 0:
                conditioning_ids = self.fg_representative[logits_feature.argmax(dim=1)]
            else:
                conditioning_ids = logits_feature.argmax(dim=1)

        # ── Head B: a_progress 분류 ───────────────────────────────────
        head_bc_in = [visual, f_emb]
        if s_proj is not None:
            head_bc_in.append(s_proj)
        if b_proj is not None:
            head_bc_in.append(b_proj)
        if t_proj is not None:
            head_bc_in.append(t_proj)
        bc_cat = torch.cat(head_bc_in, dim=1)

        logits_b_head = self.head_b(bc_cat)                      # (B, num_a_progress)

        # 추론용 마스킹: conditioning feature의 유효 a_progress만 허용
        fa_mask = self.feature_a_mask[conditioning_ids]         # (B, num_a_progress)
        logits_a_progress = logits_b_head.masked_fill(~fa_mask, -1e9)

        # ── Head C: b_progress 분류 ───────────────────────────────────
        logits_c_head = self.head_c(bc_cat)                      # (B, num_b_progress)

        # 추론용 마스킹: conditioning feature의 유효 b_progress만 허용
        fb_mask = self.feature_b_mask[conditioning_ids]         # (B, num_b_progress)
        logits_b_progress = logits_c_head.masked_fill(~fb_mask, -1e9)

        out = {
            "logits_feature": logits_feature,                   # 마스킹 적용 (추론용)
            "logits_a": logits_a_progress,                      # 마스킹 적용 (추론용)
            "logits_b": logits_b_progress,                      # 마스킹 적용 (추론용)
            "logits_feature_raw": logits_a_head,                # 마스킹 미적용 (CE loss용)
            "logits_a_raw": logits_b_head,                      # 마스킹 미적용 (CE loss용)
            "logits_b_raw": logits_c_head,                      # 마스킹 미적용 (CE loss용)
            "feat_probs": feat_probs,                           # soft MAE loss용
            "a_probs": F.softmax(logits_b_head, dim=1),         # soft MAE loss용
            "conditioning_ids": conditioning_ids,               # 실제 conditioning feature_id
        }

        # Regression head (실험 B: use_regression_head=True일 때만)
        if self.head_reg is not None:
            out["neg_a_pred"] = self.head_reg(bc_cat).squeeze(1)  # (B,)

        # Phase 20: neg_a 직접 14-class 분류
        out["logits_neg"] = self.head_neg(
            torch.cat(head_a_in, dim=1)
        )  # (B, 14)

        return out

    def freeze_backbone(self) -> None:
        """백본 파라미터를 동결한다 (학습 1단계)."""
        for param in self.slow_pathway.parameters():
            param.requires_grad = False
        for param in self.fast_pathway.parameters():
            param.requires_grad = False
        logger.info("SlowFast 백본 동결됨")

    def unfreeze_backbone(self) -> None:
        """백본 파라미터를 해제한다 (학습 2단계)."""
        for param in self.slow_pathway.parameters():
            param.requires_grad = True
        for param in self.fast_pathway.parameters():
            param.requires_grad = True
        logger.info("SlowFast 백본 해제됨")


def build_hierarchy_index(
    hierarchy: Dict,
    mapping: Dict,
    feature_groups: Optional[Dict] = None,
) -> Dict:
    """hierarchy.json과 mapping.json으로 계층적 인덱스를 구성한다.

    Args:
        hierarchy: hierarchy.json 파싱 결과.
        mapping: mapping.json 파싱 결과.

    Returns:
        {
            "object_to_id": Dict[str, int],
            "place_to_id": Dict[str, int],
            "feature_to_id": Dict[str, int],
            "a_progress_to_id": Dict[str, int],
            "b_progress_to_id": Dict[str, int],
            "group_to_features": Dict[int, List[int]],
                group_id → 유효한 feature_id 리스트
            "feature_to_a": Dict[int, List[int]],
                feature_id → 유효한 a_progress_id 리스트
            "feature_to_b": Dict[int, List[int]],
                feature_id → 유효한 b_progress_id 리스트
            "leaf_to_negligence": Dict[Tuple, Tuple[int,int]],
                (feature_id, a_id, b_id) → (negligence_A, negligence_B)
            "num_groups": int,
            "num_features": int,
            "num_a_progress": int,
            "num_b_progress": int,
        }
    """
    object_to_id = {v: int(k) for k, v in mapping["object"].items()}
    place_to_id = {v: int(k) for k, v in mapping["place"].items()}
    feature_to_id = {v: int(k) for k, v in mapping["feature"].items()}
    a_progress_to_id = {v: int(k) for k, v in mapping["a_progress"].items()}
    b_progress_to_id = {v: int(k) for k, v in mapping["b_progress"].items()}

    # group_id = object_id * 15 + place_id (Phase 6과 동일)
    # 단, 실제 존재하는 그룹만 카운트
    existing_groups = set()
    for obj_name in hierarchy:
        obj_id = object_to_id.get(obj_name, -1)
        if obj_id < 0:
            continue
        for place_name in hierarchy[obj_name]:
            place_id = place_to_id.get(place_name, -1)
            if place_id < 0:
                continue
            existing_groups.add(obj_id * 15 + place_id)

    group_ids_sorted = sorted(existing_groups)
    raw_gid_to_group_id = {raw: idx for idx, raw in enumerate(group_ids_sorted)}
    num_groups = len(group_ids_sorted)

    group_to_features: Dict[int, List[int]] = {i: [] for i in range(num_groups)}
    feature_to_a: Dict[int, List[int]] = {}
    feature_to_b: Dict[int, List[int]] = {}
    leaf_to_negligence: Dict = {}
    type_to_fab: Dict[int, tuple] = {}  # traffic_accident_type → (feat_id, a_id, b_id)

    for obj_name, places in hierarchy.items():
        obj_id = object_to_id.get(obj_name, -1)
        if obj_id < 0:
            continue
        for place_name, features in places.items():
            place_id = place_to_id.get(place_name, -1)
            if place_id < 0:
                continue
            raw_gid = obj_id * 15 + place_id
            group_id = raw_gid_to_group_id[raw_gid]

            for feat_name, ab_pairs in features.items():
                feat_id = feature_to_id.get(feat_name, -1)
                if feat_id < 0:
                    continue

                if feat_id not in group_to_features[group_id]:
                    group_to_features[group_id].append(feat_id)

                if feat_id not in feature_to_a:
                    feature_to_a[feat_id] = []
                if feat_id not in feature_to_b:
                    feature_to_b[feat_id] = []

                for ab_key, leaf in ab_pairs.items():
                    a_name, b_name = ab_key.split("|")
                    a_id = a_progress_to_id.get(a_name, -1)
                    b_id = b_progress_to_id.get(b_name, -1)
                    if a_id < 0 or b_id < 0:
                        continue

                    if a_id not in feature_to_a[feat_id]:
                        feature_to_a[feat_id].append(a_id)
                    if b_id not in feature_to_b[feat_id]:
                        feature_to_b[feat_id].append(b_id)

                    leaf_to_negligence[(feat_id, a_id, b_id)] = (
                        int(leaf["negligence_A"]),
                        int(leaf["negligence_B"]),
                    )

                    # traffic_accident_type → (feat_id, a_id, b_id) 역매핑
                    type_code = leaf.get("type")
                    if type_code is not None:
                        type_to_fab[int(type_code)] = (feat_id, a_id, b_id)

    # id가 연속적이지 않으므로 max_id+1을 차원으로 사용
    num_features = max(feature_to_id.values()) + 1       # 예: 0~60 → 61
    num_a_progress = max(a_progress_to_id.values()) + 1  # 예: 0~179 → 180
    num_b_progress = max(b_progress_to_id.values()) + 1  # 예: 0~173 → 174

    result = {
        "object_to_id": object_to_id,
        "place_to_id": place_to_id,
        "feature_to_id": feature_to_id,
        "a_progress_to_id": a_progress_to_id,
        "b_progress_to_id": b_progress_to_id,
        "raw_gid_to_group_id": raw_gid_to_group_id,
        "group_to_features": group_to_features,
        "feature_to_a": feature_to_a,
        "feature_to_b": feature_to_b,
        "leaf_to_negligence": leaf_to_negligence,
        "type_to_fab": type_to_fab,
        "num_groups": num_groups,
        "num_features": num_features,
        "num_a_progress": num_a_progress,
        "num_b_progress": num_b_progress,
    }

    # Phase 23: feature group 정보 추가
    if feature_groups is not None:
        feat_to_fg = {int(k): int(v)
                      for k, v in feature_groups["feature_to_group"].items()}
        result["feature_groups"] = feature_groups
        result["feature_to_fg"] = feat_to_fg

    return result
