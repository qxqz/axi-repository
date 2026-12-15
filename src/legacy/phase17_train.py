"""Phase 17: VideoMAE 백본 교체.

Phase 16 분석 결과:
    - SlowFast(2304-dim) + Spatial Context: MAE=20.98 (Phase14 19.82 미경신)
    - loss 진동(0.03~0.38), feat_acc 포화(0.69~0.70) → SlowFast 표현력 한계
    - feat_acc는 소폭 기여, a_acc/MAE ceiling 돌파 실패

Phase 17 변경사항:
    - SlowFast 백본 → VideoMAE ViT-B (MCG-NJU/videomae-base)
    - visual_dim: 2304 → 768
    - slow_frames + fast_frames 이중 입력 → frames 단일 입력 (16프레임, 224×224)
    - spatial_feat(24-dim) 유지 (Phase 16에서 feat_acc 기여 확인)
    - Head 구조: Phase 16과 동일 (차원만 변경)

warm-start: Phase 14 best_mae.pt에서 헤드 가중치 부분 재사용
    - group_embed, feature_embed, spatial_proj: 차원 동일 → 그대로 로드
    - head_a/b/c 첫 Linear: 입력 차원 불일치 → 부분 복사 생략, 랜덤 초기화
    - head_a/b/c 두 번째 Linear(512→num_classes): 차원 동일 → 그대로 로드
    - backbone(slow_pathway.*, fast_pathway.*): 이름 불일치 → 자동 무시
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_loader import load_dataset
from src.data.spatial_features import (
    SPATIAL_FEAT_DIM,
    extract_sequence_spatial_feature,
)
from src.data.video_dataset_v2 import (
    VideoHierarchicalDataset,
    _sample_frame_indices,
    compute_sample_weights_v2,
    filter_valid_samples_v2,
)
from src.models.focal_loss import FocalLoss
from src.models.ordinal_loss import MaskedOrdinalLoss
from src.models.slowfast_classifier import build_hierarchy_index
from src.models.videomae_classifier import VideoMAEHierarchicalClassifier
from src.models.flexible_backbone_classifier import (
    FlexibleBackboneClassifier,
    _BACKBONE_DIM,
    _BACKBONE_NUM_FRAMES,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── 설정 ──────────────────────────────────────────────────────────────────────

CONFIG = {
    # 데이터
    "dataset_root": "/data/cyclamen/repos/blackbox-analysis/data/"
                    "095.교통사고_영상_데이터/01.데이터",
    "mapping_path": "configs/mapping.json",
    "hierarchy_path": "configs/hierarchy.json",
    # 출력 (--exp_name으로 동적으로 override됨)
    "output_dir": "/local_datasets/cyclamen/202609/output",
    "checkpoint_dir": "/data/cyclamen/repos/202609/outputs/checkpoints/phase17_car",
    "eval_json": "/data/cyclamen/repos/202609/outputs/phase17_car_eval.json",
    "history_json": "/data/cyclamen/repos/202609/outputs/phase17_car_history.json",
    # 사고 객체 필터 (0=차대차)
    "object_id": 0,
    # warm-start 체크포인트 (--resume 인자로 전달)
    "resume_ckpt": None,
    # ── Phase 17: VideoMAE 설정 ───────────────────────────────────────────────
    "videomae_model_name": "MCG-NJU/videomae-base",
    "num_frames": 16,         # VideoMAE 권장 입력 프레임 수
    "frame_size": 224,        # VideoMAE 권장 해상도
    # 모델 하이퍼파라미터 (헤드 구조는 Phase 16과 동일)
    "group_embed_dim": 32,
    "feature_embed_dim": 64,
    "dropout": 0.3,
    # 학습
    "epochs": 60,
    "freeze_epochs": 5,           # ViT는 더 크므로 freeze 기간 연장 (Phase 16: 3)
    "backbone_warmup_epochs": 5,
    "batch_size": 2,
    "grad_accum_steps": 4,
    "lr_head": 5e-4,              # 헤드 LR (Phase 16: 1e-3 → 안정화)
    "lr_backbone": 5e-6,          # ViT 백본 LR (Phase 16: 1e-5 → 더 작게)
    "weight_decay": 1e-4,
    "val_ratio": 0.2,
    "num_workers": 2,
    "patience": 15,
    # GT conditioning (항상 GT feature 사용)
    "gt_hard_prob": 1.0,
    # FocalLoss
    "focal_gamma": 2.0,
    "focal_alpha_cap": 100,
    # LR Scheduler (ReduceLROnPlateau)
    "scheduler_patience": 7,
    "scheduler_factor": 0.5,
    "scheduler_min_lr": 1e-6,
    # Soft MAE (curriculum)
    "loss_w_feature": 1.0,
    "loss_w_a": 1.0,
    "loss_w_b": 1.0,
    "loss_w_soft_mae_max": 0.1,
    "soft_mae_min_feat_acc": 0.65,
    # Spatial Context Feature (Phase 16 동일, 유지)
    "spatial_feat_dim": SPATIAL_FEAT_DIM,  # 24-dim
    # Ordinal Loss 비활성화 (Phase 15 결과 퇴보 확인)
    "ordinal_sigma": 1.5,
    "loss_w_ordinal": 0.0,
    # Regression Head 비활성화
    "use_regression_head": False,
    "loss_w_regression": 0.0,
    "lr_head_reg": 5e-4,
    # 재현성
    "seed": 42,
}

_TEMPORAL_LATE_BIAS_FEATURE_IDS: Optional[List[int]] = None


# ── 유틸리티 ──────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _stratified_split(
    items: List[Dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    from collections import defaultdict
    rng = np.random.RandomState(seed)
    group_indices: Dict[int, List[int]] = defaultdict(list)
    for i, item in enumerate(items):
        group_indices[item["group_id"]].append(i)

    train_idx, val_idx = [], []
    for gid, idxs in group_indices.items():
        idxs = list(idxs)
        rng.shuffle(idxs)
        n_val = max(1, int(len(idxs) * val_ratio))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])

    return [items[i] for i in train_idx], [items[i] for i in val_idx]


def build_focal_loss_from_items(
    items: List[Dict],
    num_classes: int,
    gamma: float = 2.0,
    alpha_cap: int = 100,
    id_key: str = "feature_id",
) -> FocalLoss:
    """빈도 기반 FocalLoss 생성."""
    counts = Counter(item[id_key] for item in items)
    alpha = torch.ones(num_classes, dtype=torch.float32)
    for cid in range(num_classes):
        cnt = min(counts.get(cid, 1), alpha_cap)
        alpha[cid] = alpha_cap / cnt
    alpha = alpha / alpha.mean()
    logger.info(
        f"FocalLoss({id_key}) alpha: min={alpha.min():.2f} max={alpha.max():.2f} "
        f"mean={alpha.mean():.2f}"
    )
    return FocalLoss(gamma=gamma, alpha=alpha)


def compute_sample_weights_v3(items: List[Dict], alpha_cap: int = 100) -> List[float]:
    """group_id 기반 WeightedSampler 가중치."""
    group_counts = Counter(item["group_id"] for item in items)
    return [1.0 / group_counts[item["group_id"]] for item in items]


def get_temporal_failure_feature_ids(hierarchy_index: Dict, mapping: Dict) -> List[int]:
    """역주행/추월/합류 등 Layer 1 실패 feature_id 목록 추출."""
    target_names = {"역주행사고중앙선침범", "추월사고", "합류", "차로감소도로합류"}
    feature_to_id = hierarchy_index["feature_to_id"]
    result = []
    for name, fid in feature_to_id.items():
        if any(t in name for t in target_names):
            result.append(fid)
            logger.info(f"  temporal 실패 feature: {name!r} → id={fid}")
    return result


def get_soft_mae_weight(val_feat_acc: float, cfg: Dict) -> float:
    """Curriculum soft MAE 가중치 계산."""
    min_acc = cfg["soft_mae_min_feat_acc"]
    max_w = cfg["loss_w_soft_mae_max"]
    if val_feat_acc < min_acc:
        return 0.0
    ramp = min(1.0, (val_feat_acc - min_acc) / (0.80 - min_acc))
    return max_w * ramp


def sample_conditioning_mode(gt_hard_prob: float) -> str:
    """배치마다 conditioning mode를 확률적으로 결정."""
    if random.random() < gt_hard_prob:
        return "gt_hard"
    return "topk_sample"


# ── Phase 17 Dataset ──────────────────────────────────────────────────────────

class VideoHierarchicalDatasetV10(VideoHierarchicalDataset):
    """Phase 10+ 용 Dataset. feature_id별 late_bias 차등 적용."""

    def __init__(
        self,
        items: List[Dict],
        temporal_failure_ids: Optional[List[int]] = None,
        **kwargs,
    ) -> None:
        super().__init__(items, **kwargs)
        self.temporal_failure_ids = set(temporal_failure_ids or [])
        self._default_bias = kwargs.get("late_bias", 0.7)

    def __getitem__(self, idx: int) -> Tuple:
        item = self.items[idx]
        feature_id = item["feature_id"]
        if feature_id in self.temporal_failure_ids:
            orig_bias = self.late_bias
            self.late_bias = 0.3
            result = super().__getitem__(idx)
            self.late_bias = orig_bias
        else:
            result = super().__getitem__(idx)
        return result


class VideoHierarchicalDatasetV17(VideoHierarchicalDatasetV10):
    """Phase 17용 Dataset.

    VideoMAE 단일 스트림 입력: (num_frames, 3, frame_size, frame_size)
    Spatial feature 추가 반환.

    반환 8-tuple:
        (frames, group_id, feature_id, a_progress_id, b_progress_id,
         neg_a, neg_b, spatial_feat)

    Phase 16 대비 변경:
        - slow_frames + fast_frames 이중 출력 → frames 단일 출력
        - t_slow/fast_size 파라미터 → num_frames/frame_size 파라미터
    """

    def __init__(
        self,
        items: List[Dict],
        temporal_failure_ids: Optional[List[int]] = None,
        num_frames: int = 16,
        frame_size: int = 224,
        late_bias: float = 0.7,
        augment: bool = False,
    ) -> None:
        # 부모 클래스(VideoHierarchicalDataset)는 t_slow/t_fast/slow_size/fast_size를
        # 사용하므로, num_frames/frame_size를 slow 파라미터로 전달
        super().__init__(
            items,
            temporal_failure_ids=temporal_failure_ids,
            t_slow=num_frames,
            t_fast=num_frames,   # fast 미사용, slow와 동일하게 설정
            slow_size=frame_size,
            fast_size=frame_size,
            late_bias=late_bias,
            augment=augment,
        )
        self.num_frames = num_frames
        self.frame_size = frame_size

    def __getitem__(self, idx: int) -> Tuple:
        item = self.items[idx]
        feature_id = item["feature_id"]

        # late_bias 조정 (temporal 실패 feature는 전반부 편향)
        if feature_id in self.temporal_failure_ids:
            orig_bias = self.late_bias
            self.late_bias = 0.3
            result_base = VideoHierarchicalDataset.__getitem__(self, idx)
            self.late_bias = orig_bias
        else:
            result_base = VideoHierarchicalDataset.__getitem__(self, idx)

        # result_base: (slow_frames, fast_frames, group_id, feature_id,
        #               a_progress_id, b_progress_id, neg_a, neg_b)
        (slow_frames, _fast_frames, group_id, feat_id,
         a_id, b_id, neg_a, neg_b) = result_base

        # slow_frames가 (num_frames, 3, frame_size, frame_size) — VideoMAE 입력으로 사용
        frames = slow_frames  # (num_frames, 3, frame_size, frame_size)

        # Spatial feature 추출 (Phase 16과 동일)
        image_labels = item["sample"].image_labels
        try:
            cap = cv2.VideoCapture(str(item["sample"].video_path))
            total_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
            cap.release()
        except Exception:
            total_frames = max(len(image_labels), 1)

        frame_indices = _sample_frame_indices(
            total_frames, self.num_frames, self.late_bias,
        )
        spatial_np = extract_sequence_spatial_feature(image_labels, frame_indices)
        spatial_feat = torch.from_numpy(spatial_np).float()

        return (frames, group_id, feat_id, a_id, b_id, neg_a, neg_b, spatial_feat)


# ── 평가 함수 ─────────────────────────────────────────────────────────────────

def _compute_rank_mae(
    pred_ids: torch.Tensor,
    gt_ids: torch.Tensor,
    feature_ids: torch.Tensor,
    feature_to_valid: Dict[int, List[int]],
) -> float:
    """유효 클래스 내 예측 순위 오류 평균 계산 (ordinal 진단용)."""
    errors = []
    for i in range(len(pred_ids)):
        fid = feature_ids[i].item()
        valid = sorted(feature_to_valid.get(fid, []))
        if len(valid) <= 1:
            continue
        pid = pred_ids[i].item()
        gid = gt_ids[i].item()
        if pid not in valid or gid not in valid:
            continue
        errors.append(abs(valid.index(pid) - valid.index(gid)))
    return float(np.mean(errors)) if errors else 0.0


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    hierarchy_index: Dict,
) -> Dict:
    """Phase 17 모델 평가.

    "soft" 모드로 추론. oracle 지표: GT feature_id로 conditioning 후 a/b_acc 측정.
    """
    model.eval()
    leaf_to_neg = hierarchy_index["leaf_to_negligence"]
    feature_to_a = hierarchy_index["feature_to_a"]
    feature_to_b = hierarchy_index["feature_to_b"]

    mae_list = []
    feat_correct = a_correct = b_correct = 0
    a_oracle_correct = b_oracle_correct = 0
    within_10 = within_20 = 0
    total = 0

    feat_topk = {1: 0, 3: 0, 5: 0}
    neg_coverage_10 = 0

    all_a_pred, all_a_gt, all_a_fids = [], [], []
    all_b_pred, all_b_gt, all_b_fids = [], [], []

    with torch.no_grad():
        for batch in loader:
            (frames, grp_ids, feat_ids, a_ids, b_ids,
             neg_a, neg_b, spatial_feat_batch) = batch

            frames = frames.to(device)
            grp_ids = grp_ids.to(device)
            feat_ids_dev = feat_ids.to(device)
            spatial_feat_dev = spatial_feat_batch.to(device)

            # ── 표준 추론 (soft mode) ────────────────────────────────
            out = model(
                frames=frames,
                group_ids=grp_ids,
                conditioning_mode="soft",
                spatial_feat=spatial_feat_dev,
            )

            logits_feat = out["logits_feature"]
            logits_a = out["logits_a"]
            logits_b = out["logits_b"]

            feat_pred = logits_feat.argmax(dim=1).cpu()
            a_pred = logits_a.argmax(dim=1).cpu()
            b_pred = logits_b.argmax(dim=1).cpu()

            B = frames.size(0)

            # rank_mae 계산용 누적
            all_a_pred.append(a_pred)
            all_a_gt.append(a_ids)
            all_a_fids.append(feat_ids)
            all_b_pred.append(b_pred)
            all_b_gt.append(b_ids)
            all_b_fids.append(feat_ids)

            # Top-K recall
            for k in feat_topk:
                topk_preds = logits_feat.cpu().topk(
                    min(k, logits_feat.size(1)), dim=1
                ).indices
                match = (topk_preds == feat_ids.unsqueeze(1)).any(dim=1)
                feat_topk[k] += match.sum().item()

            # neg coverage (top-3³)
            feat_top3 = logits_feat.cpu().topk(min(3, logits_feat.size(1)), dim=1).indices
            a_top3 = logits_a.cpu().topk(min(3, logits_a.size(1)), dim=1).indices
            b_top3 = logits_b.cpu().topk(min(3, logits_b.size(1)), dim=1).indices

            for i in range(B):
                gt_neg_a = neg_a[i].item()
                covered = False
                for fk in feat_top3[i]:
                    for ak in a_top3[i]:
                        for bk in b_top3[i]:
                            neg = leaf_to_neg.get((fk.item(), ak.item(), bk.item()))
                            if neg and abs(neg[0] - gt_neg_a) <= 10:
                                covered = True
                                break
                        if covered:
                            break
                    if covered:
                        break
                if covered:
                    neg_coverage_10 += 1

            # Top-1 지표
            for i in range(B):
                fp = feat_pred[i].item()
                ap = a_pred[i].item()
                bp = b_pred[i].item()
                neg = leaf_to_neg.get((fp, ap, bp))
                pred_neg_a = neg[0] if neg else 50
                gt_neg_a = neg_a[i].item()
                err = abs(pred_neg_a - gt_neg_a)
                mae_list.append(err)
                if err <= 10:
                    within_10 += 1
                if err <= 20:
                    within_20 += 1
                if fp == feat_ids[i].item():
                    feat_correct += 1
                if ap == a_ids[i].item():
                    a_correct += 1
                if bp == b_ids[i].item():
                    b_correct += 1

            total += B

            # ── Oracle 평가 (gt_hard mode) ───────────────────────────
            out_oracle = model(
                frames=frames,
                group_ids=grp_ids,
                feature_ids=feat_ids_dev,
                conditioning_mode="gt_hard",
                spatial_feat=spatial_feat_dev,
            )
            a_oracle_pred = out_oracle["logits_a"].argmax(dim=1).cpu()
            b_oracle_pred = out_oracle["logits_b"].argmax(dim=1).cpu()
            a_oracle_correct += (a_oracle_pred == a_ids).sum().item()
            b_oracle_correct += (b_oracle_pred == b_ids).sum().item()

    if total == 0:
        return {}

    a_rank_mae = _compute_rank_mae(
        torch.cat(all_a_pred), torch.cat(all_a_gt),
        torch.cat(all_a_fids), feature_to_a,
    )
    b_rank_mae = _compute_rank_mae(
        torch.cat(all_b_pred), torch.cat(all_b_gt),
        torch.cat(all_b_fids), feature_to_b,
    )

    return {
        "mae": float(np.mean(mae_list)),
        "feature_acc": feat_correct / total,
        "a_acc": a_correct / total,
        "b_acc": b_correct / total,
        "a_acc_oracle": a_oracle_correct / total,
        "b_acc_oracle": b_oracle_correct / total,
        "within_10": within_10 / total,
        "within_20": within_20 / total,
        "feat_top1_recall": feat_topk[1] / total,
        "feat_top3_recall": feat_topk[3] / total,
        "feat_top5_recall": feat_topk[5] / total,
        "neg_coverage_10_top3": neg_coverage_10 / total,
        "a_rank_mae": a_rank_mae,
        "b_rank_mae": b_rank_mae,
        "n_samples": total,
    }


# ── 학습 함수 ─────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: Dict,
    epoch: int,
    focal_feat: FocalLoss,
    focal_a: FocalLoss,
    focal_b: FocalLoss,
    ordinal_a: MaskedOrdinalLoss,
    ordinal_b: MaskedOrdinalLoss,
    w_soft: float,
    w_ord: float,
    w_reg: float,
) -> float:
    """한 에폭 학습 (Phase 16과 동일한 loss 구조)."""
    model.train()

    w_feat = cfg["loss_w_feature"]
    w_a = cfg["loss_w_a"]
    w_b = cfg["loss_w_b"]
    grad_accum = cfg["grad_accum_steps"]
    gt_hard_prob = cfg["gt_hard_prob"]

    total_loss = 0.0
    n_batches = 0
    gt_hard_count = 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        (frames, grp_ids, feat_ids, a_ids, b_ids,
         neg_a, neg_b, spatial_feat_batch) = batch

        frames = frames.to(device)
        grp_ids = grp_ids.to(device)
        feat_ids_dev = feat_ids.to(device)
        a_ids_dev = a_ids.to(device)
        b_ids_dev = b_ids.to(device)
        neg_a_dev = neg_a.float().to(device)
        spatial_feat_dev = spatial_feat_batch.to(device)

        mode = sample_conditioning_mode(gt_hard_prob)
        if mode == "gt_hard":
            gt_hard_count += 1

        out = model(
            frames=frames,
            group_ids=grp_ids,
            feature_ids=feat_ids_dev,
            conditioning_mode=mode,
            spatial_feat=spatial_feat_dev,
        )

        valid_feat = feat_ids_dev != -1
        valid_a = a_ids_dev != -1
        valid_b = b_ids_dev != -1

        # ── FocalLoss ─────────────────────────────────────────────────
        loss_feat = (
            focal_feat(out["logits_feature_raw"][valid_feat], feat_ids_dev[valid_feat])
            if valid_feat.any()
            else torch.tensor(0.0, device=device)
        )
        loss_a = (
            focal_a(out["logits_a_raw"][valid_a], a_ids_dev[valid_a])
            if valid_a.any()
            else torch.tensor(0.0, device=device)
        )
        loss_b = (
            focal_b(out["logits_b_raw"][valid_b], b_ids_dev[valid_b])
            if valid_b.any()
            else torch.tensor(0.0, device=device)
        )

        if torch.isnan(loss_feat) or torch.isnan(loss_a) or torch.isnan(loss_b):
            logger.error(
                f"NaN detected step={step}: "
                f"feat={loss_feat.item():.4f} a={loss_a.item():.4f} b={loss_b.item():.4f}"
            )
            optimizer.zero_grad()
            continue

        # ── Ordinal Loss (비활성화, w_ord=0.0) ────────────────────────
        loss_ord_a = torch.tensor(0.0, device=device)
        loss_ord_b = torch.tensor(0.0, device=device)
        if w_ord > 0:
            if valid_a.any():
                loss_ord_a = ordinal_a(
                    out["logits_a_raw"][valid_a],
                    a_ids_dev[valid_a],
                    feat_ids_dev[valid_a],
                )
            if valid_b.any():
                loss_ord_b = ordinal_b(
                    out["logits_b_raw"][valid_b],
                    b_ids_dev[valid_b],
                    feat_ids_dev[valid_b],
                )

        # ── Curriculum Soft MAE ───────────────────────────────────────
        loss_soft = torch.tensor(0.0, device=device)
        if w_soft > 0 and hasattr(model, "neg_a_table") and model.neg_a_table is not None:
            feat_probs = out["feat_probs"]
            a_probs = out["a_probs"]
            table = model.neg_a_table
            valid_mask = (table > 0).float()
            masked_table = table * valid_mask
            expected_neg_row = feat_probs @ masked_table
            expected_neg_a = (expected_neg_row * a_probs).sum(dim=1)
            if not torch.isnan(expected_neg_a).any():
                loss_soft = F.l1_loss(expected_neg_a, neg_a_dev)

        # ── Regression Loss (비활성화, w_reg=0.0) ─────────────────────
        loss_reg = torch.tensor(0.0, device=device)
        if w_reg > 0 and "neg_a_pred" in out:
            loss_reg = F.l1_loss(out["neg_a_pred"], neg_a_dev)

        # ── 최종 Loss 합산 ─────────────────────────────────────────────
        loss = (
            w_feat * loss_feat
            + w_a * (loss_a + w_ord * loss_ord_a)
            + w_b * (loss_b + w_ord * loss_ord_b)
            + w_soft * loss_soft
            + w_reg * loss_reg
        ) / grad_accum
        loss.backward()

        total_loss += loss.item() * grad_accum
        n_batches += 1

        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        if (step + 1) % 500 == 0:
            avg = total_loss / n_batches
            gt_ratio = gt_hard_count / (step + 1)
            logger.info(
                f"  Epoch {epoch} [{step+1}/{len(loader)}] "
                f"loss={avg:.4f} gt_hard={gt_ratio:.2f} "
                f"focal_a={loss_a.item():.4f} focal_b={loss_b.item():.4f} "
                f"soft={loss_soft.item():.4f}"
            )

    logger.info(
        f"  Epoch {epoch} gt_hard 비율: {gt_hard_count}/{n_batches} "
        f"({gt_hard_count / max(n_batches, 1):.2f})"
    )
    return total_loss / max(n_batches, 1)


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 17: VideoMAE 백본 교체"
    )
    parser.add_argument("--debug", action="store_true",
                        help="디버그 모드 (100샘플, 3 epoch)")
    parser.add_argument("--split", default="Training",
                        choices=["Training", "Validation"])
    parser.add_argument("--resume", type=str, default=None,
                        help="warm-start 체크포인트 경로 (Phase 14 best_mae.pt 권장)")
    parser.add_argument("--resume_training", action="store_true",
                        help="동일 Phase 이어서 학습 (optimizer/scheduler/epoch 복원)")
    parser.add_argument("--exp_name", type=str, default="phase17",
                        help="실험명 (checkpoint_dir 경로 결정)")
    parser.add_argument("--backbone", type=str, default=None,
                        choices=["videomae-large", "xclip-base"],
                        help="frozen backbone 모드 (Phase 32)")
    args = parser.parse_args()

    set_seed(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    cfg = CONFIG.copy()

    # --exp_name으로 출력 경로 동적 설정
    exp = args.exp_name
    ckpt_base = "/data/cyclamen/repos/202609/outputs/checkpoints"
    out_base = "/data/cyclamen/repos/202609/outputs"
    cfg["checkpoint_dir"] = f"{ckpt_base}/{exp}_car"
    cfg["eval_json"] = f"{out_base}/{exp}_car_eval.json"
    cfg["history_json"] = f"{out_base}/{exp}_car_history.json"

    if args.resume:
        cfg["resume_ckpt"] = args.resume

    # --backbone: frozen backbone 모드 (Phase 32)
    if args.backbone:
        cfg["backbone_name"] = args.backbone
        cfg["num_frames"] = _BACKBONE_NUM_FRAMES[args.backbone]
        cfg["freeze_epochs"] = 0
        cfg["backbone_warmup_epochs"] = 0
        cfg["lr_backbone"] = 0.0
        cfg["lr_head"] = 1e-3  # backbone frozen이므로 head LR 높임
        logger.info(
            f"[Frozen Backbone] {args.backbone} | "
            f"num_frames={cfg['num_frames']} | lr_head={cfg['lr_head']:.1e}"
        )

    w_reg = cfg["loss_w_regression"] if cfg["use_regression_head"] else 0.0

    if args.debug:
        cfg["epochs"] = 3
        cfg["freeze_epochs"] = 0
        cfg["backbone_warmup_epochs"] = 1
        cfg["patience"] = 999
        cfg["scheduler_patience"] = 2
        logger.info("디버그 모드: 100샘플, 3 epoch")

    logger.info(
        f"실험 설정: exp_name={exp} | "
        f"videomae={cfg['videomae_model_name']} | "
        f"num_frames={cfg['num_frames']} frame_size={cfg['frame_size']} | "
        f"spatial_feat_dim={cfg['spatial_feat_dim']} | "
        f"lr_head={cfg['lr_head']:.1e} lr_backbone={cfg['lr_backbone']:.1e}"
    )

    Path(cfg["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)

    # ── 매핑/계층 로드 ─────────────────────────────────────────────────
    logger.info("[Step 1] mapping/hierarchy 로드")
    with open(cfg["mapping_path"], encoding="utf-8") as f:
        mapping = json.load(f)
    with open(cfg["hierarchy_path"], encoding="utf-8") as f:
        hierarchy = json.load(f)
    h_index = build_hierarchy_index(hierarchy, mapping)
    logger.info(
        f"  그룹: {h_index['num_groups']} | feature: {h_index['num_features']} | "
        f"a_progress: {h_index['num_a_progress']} | b_progress: {h_index['num_b_progress']}"
    )

    logger.info("[Step 1-B] Layer 1 실패 feature ID 추출")
    temporal_fail_ids = get_temporal_failure_feature_ids(h_index, mapping)
    logger.info(f"  temporal 실패 feature 수: {len(temporal_fail_ids)}")

    # ── 데이터셋 로드 ──────────────────────────────────────────────────
    logger.info("[Step 2] 데이터셋 로드")
    samples = load_dataset(cfg["dataset_root"], split=args.split, cache=True)
    logger.info(f"  총 샘플: {len(samples)}")
    if args.debug:
        samples = samples[:200]

    # ── 유효 샘플 필터링 ───────────────────────────────────────────────
    logger.info("[Step 3] 유효 샘플 필터링")
    items = filter_valid_samples_v2(samples, h_index, object_id=cfg.get("object_id"))
    logger.info(f"  유효 샘플: {len(items)}")
    if args.debug:
        items = items[:100]
    if len(items) == 0:
        logger.error("유효 샘플이 없습니다.")
        return

    feat_counts = Counter(item["feature_id"] for item in items)
    rare_feats = [(fid, cnt) for fid, cnt in feat_counts.items() if cnt < 100]
    logger.info(f"  희소 feature (n<100): {len(rare_feats)}개 — {rare_feats[:10]}")

    # ── Train/Val 분할 ─────────────────────────────────────────────────
    logger.info("[Step 4] Train/Val 분할")
    train_items, val_items = _stratified_split(
        items, val_ratio=cfg["val_ratio"], seed=cfg["seed"]
    )
    logger.info(f"  Train: {len(train_items)}, Val: {len(val_items)}")

    # ── DataLoader 구성 ────────────────────────────────────────────────
    logger.info("[Step 5] DataLoader 구성")

    train_ds = VideoHierarchicalDatasetV17(
        train_items,
        temporal_failure_ids=temporal_fail_ids,
        num_frames=cfg["num_frames"],
        frame_size=cfg["frame_size"],
        late_bias=0.7,
        augment=True,
    )
    val_ds = VideoHierarchicalDatasetV17(
        val_items,
        temporal_failure_ids=None,
        num_frames=cfg["num_frames"],
        frame_size=cfg["frame_size"],
        late_bias=0.7,
        augment=False,
    )

    weights = compute_sample_weights_v3(train_items, alpha_cap=cfg["focal_alpha_cap"])
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        sampler=sampler,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )

    # ── FocalLoss 준비 ─────────────────────────────────────────────────
    logger.info("[Step 5-B] FocalLoss 준비")
    focal_feat = build_focal_loss_from_items(
        train_items, num_classes=h_index["num_features"],
        gamma=cfg["focal_gamma"], alpha_cap=cfg["focal_alpha_cap"],
        id_key="feature_id",
    ).to(device)
    focal_a = build_focal_loss_from_items(
        train_items, num_classes=h_index["num_a_progress"],
        gamma=cfg["focal_gamma"], alpha_cap=cfg["focal_alpha_cap"],
        id_key="a_progress_id",
    ).to(device)
    focal_b = build_focal_loss_from_items(
        train_items, num_classes=h_index["num_b_progress"],
        gamma=cfg["focal_gamma"], alpha_cap=cfg["focal_alpha_cap"],
        id_key="b_progress_id",
    ).to(device)

    # ── Ordinal Loss 준비 (비활성화, 구조 유지) ─────────────────────────
    logger.info("[Step 5-C] Ordinal Loss 준비 (w_ord=0.0, 비활성화)")
    ordinal_a = MaskedOrdinalLoss(
        feature_to_valid=h_index["feature_to_a"],
        sigma=cfg["ordinal_sigma"],
        reduction="mean",
    ).to(device)
    ordinal_b = MaskedOrdinalLoss(
        feature_to_valid=h_index["feature_to_b"],
        sigma=cfg["ordinal_sigma"],
        reduction="mean",
    ).to(device)

    # ── 모델 초기화 ────────────────────────────────────────────────────
    if cfg.get("backbone_name"):
        backbone_name = cfg["backbone_name"]
        logger.info(f"[Step 6] 모델 초기화 (FlexibleBackboneClassifier: {backbone_name})")
        model = FlexibleBackboneClassifier(
            num_groups=h_index["num_groups"],
            num_features=h_index["num_features"],
            num_a_progress=h_index["num_a_progress"],
            num_b_progress=h_index["num_b_progress"],
            feature_to_a=h_index["feature_to_a"],
            feature_to_b=h_index["feature_to_b"],
            group_to_features=h_index["group_to_features"],
            backbone_name=backbone_name,
            group_embed_dim=cfg["group_embed_dim"],
            feature_embed_dim=cfg["feature_embed_dim"],
            dropout=cfg["dropout"],
            leaf_to_negligence=h_index["leaf_to_negligence"],
            spatial_feat_dim=cfg["spatial_feat_dim"],
        ).to(device)
    else:
        logger.info("[Step 6] 모델 초기화 (VideoMAEHierarchicalClassifier)")
        model = VideoMAEHierarchicalClassifier(
            num_groups=h_index["num_groups"],
            num_features=h_index["num_features"],
            num_a_progress=h_index["num_a_progress"],
            num_b_progress=h_index["num_b_progress"],
            feature_to_a=h_index["feature_to_a"],
            feature_to_b=h_index["feature_to_b"],
            group_to_features=h_index["group_to_features"],
            group_embed_dim=cfg["group_embed_dim"],
            feature_embed_dim=cfg["feature_embed_dim"],
            dropout=cfg["dropout"],
            leaf_to_negligence=h_index["leaf_to_negligence"],
            use_regression_head=cfg["use_regression_head"],
            spatial_feat_dim=cfg["spatial_feat_dim"],
            videomae_model_name=cfg["videomae_model_name"],
        ).to(device)

    resume_path = cfg.get("resume_ckpt")
    _resume_ckpt_data: Optional[dict] = None
    if resume_path and Path(resume_path).exists():
        logger.info(f"  resume: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        ckpt_state = ckpt["model_state"]

        model_state = model.state_dict()
        shape_mismatch = {}
        for k in list(ckpt_state.keys()):
            if k in model_state and ckpt_state[k].shape != model_state[k].shape:
                shape_mismatch[k] = ckpt_state.pop(k)
        if shape_mismatch:
            logger.info(
                f"  shape mismatch 키 제외 (랜덤 초기화 유지): "
                f"{list(shape_mismatch.keys())}"
            )

        # Phase 14 → Phase 17: backbone 키(slow_pathway.*, fast_pathway.*)는
        # 이름 불일치로 자동 무시됨
        missing, unexpected = model.load_state_dict(ckpt_state, strict=False)
        loaded_keys = [k for k in ckpt_state if k in model_state]
        logger.info(f"  로드된 키 수: {len(loaded_keys)}")
        if missing:
            backbone_missing = [k for k in missing if k.startswith("backbone.")]
            other_missing = [k for k in missing if not k.startswith("backbone.")]
            logger.info(f"  missing (backbone): {len(backbone_missing)}개 — 정상")
            if other_missing:
                logger.warning(f"  missing (헤드): {other_missing[:5]}")
        if unexpected:
            logger.warning(f"  unexpected keys: {unexpected[:5]}")

        _resume_ckpt_data = ckpt
        logger.info(f"  ✓ 헤드 가중치 로드 완료 (saved epoch={ckpt.get('epoch', '?')})")
    else:
        logger.warning(f"  체크포인트 없음: {resume_path} → cold start")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  총 파라미터: {total_params:,} | 학습 가능: {trainable_params:,}")

    # ── Optimizer & Scheduler ──────────────────────────────────────────
    def make_optimizer() -> torch.optim.Adam:
        model.unfreeze_backbone()
        head_params = (
            list(model.head_a.parameters()) +
            list(model.head_b.parameters()) +
            list(model.head_c.parameters()) +
            list(model.group_embed.parameters()) +
            list(model.feature_embed.parameters())
        )
        if model.spatial_proj is not None:
            head_params += list(model.spatial_proj.parameters())
        if cfg["use_regression_head"] and model.head_reg is not None:
            head_params += list(model.head_reg.parameters())

        if cfg.get("backbone_name"):
            # Frozen backbone: head만 학습
            param_groups = [
                {"params": [], "lr": 0.0},  # backbone placeholder (호환성)
                {"params": head_params, "lr": cfg["lr_head"]},
            ]
        else:
            backbone_params = list(model.backbone.parameters())
            param_groups = [
                {"params": backbone_params, "lr": 0.0},   # 초기 동결
                {"params": head_params, "lr": cfg["lr_head"]},
            ]
        return torch.optim.Adam(param_groups, weight_decay=cfg["weight_decay"])

    def update_backbone_lr(optimizer: torch.optim.Adam, epoch: int) -> None:
        freeze_ep = cfg["freeze_epochs"]
        warmup_ep = cfg["backbone_warmup_epochs"]
        warmup_end = freeze_ep + warmup_ep
        if epoch <= freeze_ep:
            optimizer.param_groups[0]["lr"] = 0.0
        elif epoch <= warmup_end:
            ratio = (epoch - freeze_ep) / warmup_ep
            optimizer.param_groups[0]["lr"] = cfg["lr_backbone"] * ratio
        else:
            current = optimizer.param_groups[0]["lr"]
            if current == 0.0:
                optimizer.param_groups[0]["lr"] = cfg["lr_backbone"]

    # ── 학습 루프 ──────────────────────────────────────────────────────
    logger.info("[Step 7] 학습 시작")
    optimizer = make_optimizer()

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=cfg["scheduler_patience"],
        factor=cfg["scheduler_factor"],
        min_lr=cfg["scheduler_min_lr"],
    )

    prev_feat_acc = 0.0
    start_epoch = 1
    best_top3_recall = 0.0
    best_neg_cov10 = 0.0
    best_feat_acc = 0.0
    best_mae = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []

    ckpt_dir = Path(cfg["checkpoint_dir"])

    # resume: optimizer/scheduler/epoch 복원
    if _resume_ckpt_data is not None:
        saved_epoch = _resume_ckpt_data.get("epoch", 0)
        if args.resume_training:
            # 동일 Phase 이어서 학습: optimizer/scheduler/epoch 완전 복원
            start_epoch = saved_epoch + 1
            if "optimizer_state" in _resume_ckpt_data:
                optimizer.load_state_dict(_resume_ckpt_data["optimizer_state"])
            if "scheduler_state" in _resume_ckpt_data:
                scheduler.load_state_dict(_resume_ckpt_data["scheduler_state"])
            if "best_mae" in _resume_ckpt_data.get("val_metrics", {}):
                best_mae = _resume_ckpt_data["val_metrics"]["best_mae"]
            elif "mae" in _resume_ckpt_data.get("val_metrics", {}):
                best_mae = _resume_ckpt_data["val_metrics"]["mae"]
            logger.info(
                f"  ✓ Resume training: Ep{saved_epoch} → Ep{start_epoch}부터 이어서 학습 "
                f"(optimizer/scheduler 복원, best_mae={best_mae:.2f})"
            )
        else:
            # 이종 전환: optimizer/scheduler 새로 시작
            logger.info(
                f"  Phase 14 체크포인트(Ep{saved_epoch}) → Phase 17 Ep1부터 새 학습 시작 "
                f"(optimizer/scheduler cold start)"
            )

    def _save_ckpt(filename: str, tag: str, epoch: int, metric_val: float) -> None:
        path = ckpt_dir / filename
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "val_metrics": {**val_metrics, "best_mae": best_mae},
            "config": cfg,
        }, str(path))
        logger.info(f"  ✓ [{tag}] best 저장 → {filename} ({metric_val:.4f})")

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        update_backbone_lr(optimizer, epoch)
        backbone_lr = optimizer.param_groups[0]["lr"]
        head_lr = optimizer.param_groups[1]["lr"]
        logger.info(f"  backbone lr: {backbone_lr:.2e} | head lr: {head_lr:.2e}")

        w_soft = get_soft_mae_weight(prev_feat_acc, cfg)
        w_ord = cfg["loss_w_ordinal"]
        if w_soft > 0:
            logger.info(
                f"  [Curriculum] soft_mae 활성화: w_soft={w_soft:.3f} "
                f"(feat_acc={prev_feat_acc:.3f})"
            )

        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device, cfg, epoch,
            focal_feat=focal_feat, focal_a=focal_a, focal_b=focal_b,
            ordinal_a=ordinal_a, ordinal_b=ordinal_b,
            w_soft=w_soft, w_ord=w_ord, w_reg=w_reg,
        )
        val_metrics = evaluate(model, val_loader, device, h_index)
        elapsed = time.time() - t0

        prev_feat_acc = val_metrics.get("feature_acc", 0.0)

        logger.info(
            f"Epoch {epoch}/{cfg['epochs']} | loss={train_loss:.4f} | "
            f"MAE={val_metrics['mae']:.2f} | "
            f"feat_acc={val_metrics['feature_acc']:.4f} | "
            f"a_acc={val_metrics['a_acc']:.4f} (oracle={val_metrics['a_acc_oracle']:.4f}) | "
            f"b_acc={val_metrics['b_acc']:.4f} (oracle={val_metrics['b_acc_oracle']:.4f}) | "
            f"feat_top3={val_metrics['feat_top3_recall']:.4f} | "
            f"neg_cov10={val_metrics['neg_coverage_10_top3']:.4f} | "
            f"a_rank_mae={val_metrics['a_rank_mae']:.3f} | "
            f"head_lr={head_lr:.2e} | time={elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics,
            "head_lr": head_lr,
            "backbone_lr": backbone_lr,
            "w_ord": w_ord,
            "w_soft": w_soft,
            "w_reg": w_reg,
        })

        warmup_end = cfg["freeze_epochs"] + cfg["backbone_warmup_epochs"]
        if epoch > warmup_end:
            scheduler.step(val_metrics["mae"])

        saved_any = False

        top3_recall = val_metrics["feat_top3_recall"]
        if top3_recall > best_top3_recall:
            best_top3_recall = top3_recall
            best_epoch = epoch
            _save_ckpt("best_feat_top3.pt", "feat_top3", epoch, top3_recall)
            saved_any = True

        neg_cov = val_metrics["neg_coverage_10_top3"]
        if neg_cov > best_neg_cov10:
            best_neg_cov10 = neg_cov
            _save_ckpt("best_neg_cov10.pt", "neg_cov10", epoch, neg_cov)
            saved_any = True

        cur_mae = val_metrics["mae"]
        if cur_mae < best_mae:
            best_mae = cur_mae
            _save_ckpt("best_mae.pt", "MAE", epoch, cur_mae)
            saved_any = True

        cur_feat_acc = val_metrics["feature_acc"]
        if cur_feat_acc > best_feat_acc:
            best_feat_acc = cur_feat_acc
            _save_ckpt("best_feat_acc.pt", "feat_acc", epoch, cur_feat_acc)
            saved_any = True

        if saved_any:
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg["patience"]:
                logger.info(f"  Early stopping (patience={cfg['patience']})")
                break

    # ── 최종 평가 ──────────────────────────────────────────────────────
    logger.info("[Step 8] 최종 평가 (best_feat_top3 checkpoint)")
    best_ckpt_path = ckpt_dir / "best_feat_top3.pt"
    if best_ckpt_path.exists():
        ckpt = torch.load(str(best_ckpt_path), map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        logger.info(f"  best_feat_top3.pt 로드 완료 (epoch={ckpt.get('epoch', '?')})")
    else:
        logger.warning("  best_feat_top3.pt 없음 — 현재 모델 상태로 평가")

    final_metrics = evaluate(model, val_loader, device, h_index)
    final_metrics["best_epoch"] = best_epoch
    final_metrics["random_baseline_mae"] = 27.0
    final_metrics["phase14_best_mae"] = 19.82
    final_metrics["phase14_a_acc"] = 0.5485
    final_metrics["spatial_feat_dim"] = cfg["spatial_feat_dim"]
    final_metrics["videomae_model"] = cfg["videomae_model_name"]
    final_metrics["exp_name"] = exp

    print("\n" + "=" * 70)
    print(f"=== Phase 17 최종 평가 결과 ({exp}) ===")
    print(f"  MAE:                    {final_metrics['mae']:.4f}  "
          f"(Phase14 best={19.82:.2f} / random={27.0:.1f})")
    print(f"  Feature 분류 정확도:    {final_metrics['feature_acc']:.4f}")
    print(f"  A 움직임 정확도:        {final_metrics['a_acc']:.4f}  "
          f"[oracle={final_metrics['a_acc_oracle']:.4f}]")
    print(f"  B 움직임 정확도:        {final_metrics['b_acc']:.4f}  "
          f"[oracle={final_metrics['b_acc_oracle']:.4f}]")
    print(f"  A 순위 오류 (rank_mae): {final_metrics['a_rank_mae']:.3f}  "
          f"B 순위 오류: {final_metrics['b_rank_mae']:.3f}")
    print(f"  Feature Top-3 Recall:   {final_metrics['feat_top3_recall']:.4f}")
    print(f"  Neg ±10 Coverage(top3): {final_metrics['neg_coverage_10_top3']:.4f}")
    print(f"  ±10 이내 정확도:        {final_metrics['within_10']:.4f}")
    print(f"  ±20 이내 정확도:        {final_metrics['within_20']:.4f}")
    print("=" * 70)

    with open(cfg["eval_json"], "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2, ensure_ascii=False)
    with open(cfg["history_json"], "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    logger.info(f"✓ 결과 저장: {cfg['eval_json']}")
    logger.info(f"✓ 학습 이력: {cfg['history_json']}")


if __name__ == "__main__":
    main()
