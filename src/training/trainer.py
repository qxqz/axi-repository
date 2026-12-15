"""통합 학습 유틸리티.

phase10~17 학습 스크립트에서 공통 로직을 추출한 모듈.
set_seed, stratified split, FocalLoss 빌더, 학습/평가 루프를 제공한다.
"""

import json
import logging
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.dataset_loader import load_dataset
from src.data.video_dataset_v2 import (
    VideoHierarchicalDataset,
    filter_valid_samples_v2,
)
from src.models.focal_loss import FocalLoss
from src.models.slowfast_classifier import (
    SlowFastHierarchicalClassifier,
    build_hierarchy_index,
)

logger = logging.getLogger(__name__)


# ── 유틸리티 ──────────────────────────────────────────────────────────────────


def set_seed(seed: int) -> None:
    """재현성을 위한 시드 고정."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_split(
    items: List[Dict],
    val_ratio: float = 0.2,
    seed: int = 42,
    key: str = "group_id",
) -> Tuple[List[Dict], List[Dict]]:
    """key 기준 stratified train/val split.

    Args:
        items: filter_valid_samples_v2() 반환 리스트.
        val_ratio: validation 비율.
        seed: 랜덤 시드.
        key: 계층 분할 기준 키 ("group_id" 또는 "feature_id").

    Returns:
        (train_items, val_items) 튜플.
    """
    rng = np.random.RandomState(seed)
    group_indices: Dict[int, List[int]] = defaultdict(list)
    for i, item in enumerate(items):
        group_indices[item[key]].append(i)

    train_idx, val_idx = [], []
    for _, idxs in group_indices.items():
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
    """빈도 기반 FocalLoss 생성.

    희소 클래스에 높은 alpha를 부여하여 불균형 보정.
    """
    counts = Counter(item[id_key] for item in items)
    alpha = torch.ones(num_classes, dtype=torch.float32)
    for cid in range(num_classes):
        cnt = min(counts.get(cid, 1), alpha_cap)
        alpha[cid] = alpha_cap / cnt
    alpha = alpha / alpha.mean()
    return FocalLoss(gamma=gamma, alpha=alpha)


def compute_sample_weights(items: List[Dict]) -> List[float]:
    """group_id 기반 WeightedSampler 가중치."""
    group_counts = Counter(item["group_id"] for item in items)
    return [1.0 / group_counts[item["group_id"]] for item in items]


# ── 학습 루프 ─────────────────────────────────────────────────────────────────


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    focal_feat: FocalLoss,
    focal_a: FocalLoss,
    focal_b: FocalLoss,
    grad_accum_steps: int = 4,
    loss_weights: Optional[Dict[str, float]] = None,
) -> float:
    """한 에폭 학습.

    Args:
        loss_weights: {"feature": 1.0, "a": 1.0, "b": 1.0} 형태.

    Returns:
        평균 학습 loss.
    """
    model.train()
    lw = loss_weights or {"feature": 1.0, "a": 1.0, "b": 1.0}
    total_loss = 0.0
    n_batches = 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        slow_f, fast_f, grp_ids, feat_ids, a_ids, b_ids, neg_a, neg_b = batch

        slow_f = slow_f.to(device)
        fast_f = fast_f.to(device)
        grp_ids = grp_ids.to(device)
        feat_ids_dev = feat_ids.to(device)
        a_ids_dev = a_ids.to(device)
        b_ids_dev = b_ids.to(device)

        out = model(slow_f, fast_f, grp_ids)

        valid_feat = feat_ids_dev != -1
        valid_a = a_ids_dev != -1
        valid_b = b_ids_dev != -1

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
            logger.error(f"NaN detected step={step}")
            optimizer.zero_grad()
            continue

        loss = (
            lw["feature"] * loss_feat + lw["a"] * loss_a + lw["b"] * loss_b
        ) / grad_accum_steps
        loss.backward()

        total_loss += loss.item() * grad_accum_steps
        n_batches += 1

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

    return total_loss / max(n_batches, 1)


# ── 평가 함수 ─────────────────────────────────────────────────────────────────


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    hierarchy_index: Dict,
) -> Dict:
    """모델 평가 — MAE, 정확도, Top-K recall 보고.

    Returns:
        mae, feature_acc, a_acc, b_acc, within_10, within_20,
        feat_top3_recall, neg_coverage_10_top3 등.
    """
    model.eval()
    leaf_to_neg = hierarchy_index["leaf_to_negligence"]

    mae_list: List[float] = []
    feat_correct = a_correct = b_correct = 0
    within_10 = within_20 = 0
    total = 0
    feat_topk = {1: 0, 3: 0, 5: 0}
    neg_coverage_10 = 0

    with torch.no_grad():
        for batch in loader:
            slow_f, fast_f, grp_ids, feat_ids, a_ids, b_ids, neg_a, neg_b = batch
            slow_f = slow_f.to(device)
            fast_f = fast_f.to(device)
            grp_ids = grp_ids.to(device)

            out = model(slow_f, fast_f, grp_ids)

            logits_feat = out["logits_feature"]
            logits_a = out["logits_a"]
            logits_b = out["logits_b"]

            feat_pred = logits_feat.argmax(dim=1).cpu()
            a_pred = logits_a.argmax(dim=1).cpu()
            b_pred = logits_b.argmax(dim=1).cpu()
            B = slow_f.size(0)

            # Top-K recall (feature)
            for k in feat_topk:
                topk_preds = logits_feat.cpu().topk(
                    min(k, logits_feat.size(1)), dim=1
                ).indices
                match = (topk_preds == feat_ids.unsqueeze(1)).any(dim=1)
                feat_topk[k] += match.sum().item()

            # Neg ±10 coverage (top-3³ 조합)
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
                fp, ap, bp = feat_pred[i].item(), a_pred[i].item(), b_pred[i].item()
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

    if total == 0:
        return {}

    return {
        "mae": float(np.mean(mae_list)),
        "feature_acc": feat_correct / total,
        "a_acc": a_correct / total,
        "b_acc": b_correct / total,
        "within_10": within_10 / total,
        "within_20": within_20 / total,
        "feat_top1_recall": feat_topk[1] / total,
        "feat_top3_recall": feat_topk[3] / total,
        "feat_top5_recall": feat_topk[5] / total,
        "neg_coverage_10_top3": neg_coverage_10 / total,
        "n_samples": total,
    }
