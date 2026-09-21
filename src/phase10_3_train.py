"""Phase 10-3: Phase 10-2 best checkpoint에서 warm-start 재학습.

Phase 9 대비 핵심 변경사항:
    1. FocalLoss (gamma=2.0, alpha=feature_freq_based):
       희소 feature(역주행/추월/합류 등 n<100)에 높은 가중치
       → Layer 1 실패 개선 목표

    2. Curriculum soft MAE:
       val_feat_acc >= 0.40 달성 후 soft MAE를 서서히 활성화 (0 → 0.2)
       neg_a_table의 0값 셀 마스킹으로 NaN 방지
       → Phase 8/9에서 soft_mae=0.0 지속 문제 해결

    3. WeightedSampler 개선:
       feature_id 빈도 기반 weight 추가 (min(freq, 100) 클리핑)
       역주행/추월/합류는 late_bias=0.3으로 전체 시퀀스 학습

    4. 저장 기준: MAE → feature_top3_recall
       HITL 핵심 지표에 맞춰 best model 선정 기준 변경

    5. patience=10 (Phase 9의 7에서 상향)

Phase 10-A: 위 변경만 적용 (flow 제거, SlowFastHierarchicalClassifier 재사용)
Phase 10-B: Phase 10-A 체크포인트 + Gated soft embedding (slowfast_classifier.py 수정)
"""

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_loader import load_dataset
from src.data.video_dataset_v2 import (
    VideoHierarchicalDataset,
    compute_sample_weights_v2,
    filter_valid_samples_v2,
)
from src.models.focal_loss import FocalLoss
from src.models.slowfast_classifier import (
    SlowFastHierarchicalClassifier,
    build_hierarchy_index,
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
    # 출력
    "output_dir": "/local_datasets/cyclamen/202609/output",
    "checkpoint_dir": "/data/cyclamen/repos/202609/outputs/checkpoints/phase10_3_car",
    "eval_json": "/data/cyclamen/repos/202609/outputs/phase10_3_car_eval.json",
    "history_json": "/data/cyclamen/repos/202609/outputs/phase10_3_car_history.json",
    # 사고 객체 필터 (0=차대차)
    "object_id": 0,
    # warm-start 체크포인트 (Phase 10-2 best, Job 141922 Ep25)
    "resume_ckpt": "/data/cyclamen/repos/202609/outputs/checkpoints/phase10_2_car/phase10_2_best.pt",
    # 모델 하이퍼파라미터 (Phase 8/9와 동일)
    "t_slow": 8,
    "t_fast": 32,
    "slow_size": 224,
    "fast_size": 96,
    "group_embed_dim": 32,
    "feature_embed_dim": 64,
    "dropout": 0.3,
    # 학습
    "epochs": 40,
    "freeze_epochs": 0,       # warm-start: 처음부터 backbone 해제
    "backbone_warmup_epochs": 3,
    "batch_size": 2,
    "grad_accum_steps": 4,
    "lr_head": 3e-4,
    "lr_backbone": 1e-5,
    "weight_decay": 1e-4,
    "val_ratio": 0.2,
    "num_workers": 2,
    "patience": 10,           # Phase 9의 7에서 상향
    # FocalLoss
    "focal_gamma": 2.0,
    "focal_alpha_cap": 100,   # 희소 클래스 alpha 클리핑 상한
    # Curriculum soft MAE
    "loss_w_feature": 1.0,
    "loss_w_a": 1.0,
    "loss_w_b": 1.0,
    "loss_w_soft_mae_max": 0.0,    # soft MAE 비활성 (FocalLoss만으로 실험)
    "soft_mae_min_feat_acc": 0.40, # soft MAE 활성화 시작 임계값 (현재 미사용)
    # 재현성
    "seed": 42,
}

# Layer 1 실패군: 전체 시퀀스 학습이 중요한 feature_id 목록
# (역주행중앙선침범, 추월사고, 합류 등 temporal feature)
# mapping.json의 feature_id 기준 — 실행 시 hierarchy_index에서 자동 추출
_TEMPORAL_LATE_BIAS_FEATURE_IDS: Optional[List[int]] = None


# ── 유틸리티 ──────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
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
    """빈도 기반 FocalLoss 생성 (feature/a_progress/b_progress 공용).

    희소 클래스 (n < alpha_cap)에 높은 alpha를 부여.
    alpha_cap으로 지나친 과중 방지.

    Args:
        items: filter_valid_samples_v2() 반환 리스트.
        num_classes: 전체 클래스 수.
        gamma: focusing 파라미터.
        alpha_cap: 빈도 클리핑 상한 (이 이상은 같은 weight 취급).
        id_key: items에서 클래스 ID를 가져올 키 ("feature_id", "a_progress_id", "b_progress_id").

    Returns:
        FocalLoss 인스턴스.
    """
    counts = Counter(item[id_key] for item in items)
    alpha = torch.ones(num_classes, dtype=torch.float32)
    for cid in range(num_classes):
        cnt = min(counts.get(cid, 1), alpha_cap)
        alpha[cid] = alpha_cap / cnt  # 희소할수록 높은 weight
    # 정규화: 평균 = 1.0
    alpha = alpha / alpha.mean()
    logger.info(
        f"FocalLoss({id_key}) alpha 통계: min={alpha.min():.2f} max={alpha.max():.2f} "
        f"mean={alpha.mean():.2f}"
    )
    return FocalLoss(gamma=gamma, alpha=alpha)


def compute_sample_weights_v3(items: List[Dict], alpha_cap: int = 100) -> List[float]:
    """Phase 10용 WeightedSampler 가중치.

    FocalLoss가 이미 희소 클래스 alpha를 담당하므로,
    Sampler는 group_id 기반 균형만 유지 (이중 부스팅 방지).

    Args:
        items: filter_valid_samples_v2() 반환 리스트.
        alpha_cap: 미사용 (인터페이스 호환 유지).

    Returns:
        샘플별 가중치 리스트.
    """
    group_counts = Counter(item["group_id"] for item in items)

    weights = []
    for item in items:
        weights.append(1.0 / group_counts[item["group_id"]])

    return weights


def get_late_bias(
    feature_id: int,
    default_bias: float = 0.7,
    temporal_bias: float = 0.3,
    temporal_ids: Optional[List[int]] = None,
) -> float:
    """feature_id에 따라 late_bias를 반환.

    Layer 1 실패군 (역주행, 추월, 합류)은 초반 시퀀스도 중요 → bias 낮춤.
    """
    if temporal_ids and feature_id in temporal_ids:
        return temporal_bias
    return default_bias


def get_temporal_failure_feature_ids(hierarchy_index: Dict, mapping: Dict) -> List[int]:
    """역주행/추월/합류 등 Layer 1 실패 feature_id 목록 추출.

    mapping.json의 feature 이름으로 탐색.
    """
    target_names = {
        "역주행사고중앙선침범",
        "추월사고",
        "합류",
        "차로감소도로합류",
    }
    feature_to_id = hierarchy_index["feature_to_id"]
    result = []
    for name, fid in feature_to_id.items():
        if any(t in name for t in target_names):
            result.append(fid)
            logger.info(f"  temporal 실패 feature: {name!r} → id={fid}")
    return result


def get_soft_mae_weight(val_feat_acc: float, cfg: Dict) -> float:
    """Curriculum soft MAE 가중치 계산.

    feat_acc가 min_feat_acc 이상일 때만 활성화.
    min → 0.7 구간에서 선형 증가.

    Args:
        val_feat_acc: 직전 epoch의 validation feature accuracy.
        cfg: CONFIG dict.

    Returns:
        soft MAE loss 가중치 (0.0 ~ loss_w_soft_mae_max).
    """
    min_acc = cfg["soft_mae_min_feat_acc"]
    max_w = cfg["loss_w_soft_mae_max"]
    if val_feat_acc < min_acc:
        return 0.0
    # min_acc → 0.7 구간에서 0 → max_w 선형 증가
    ramp = min(1.0, (val_feat_acc - min_acc) / (0.7 - min_acc))
    return max_w * ramp


# ── Feature별 late_bias를 지원하는 Dataset 래퍼 ──────────────────────────────

class VideoHierarchicalDatasetV10(VideoHierarchicalDataset):
    """Phase 10용 Dataset.

    feature_id에 따라 late_bias를 다르게 적용.
    Layer 1 실패 feature (역주행/추월/합류)는 late_bias=0.3으로 전체 시퀀스 학습.
    """

    def __init__(
        self,
        items: List[Dict],
        temporal_failure_ids: Optional[List[int]] = None,
        **kwargs,
    ) -> None:
        """VideoHierarchicalDatasetV10 초기화.

        Args:
            items: filter_valid_samples_v2() 반환 리스트.
            temporal_failure_ids: late_bias를 낮출 feature_id 목록.
            **kwargs: VideoHierarchicalDataset 파라미터.
        """
        super().__init__(items, **kwargs)
        self.temporal_failure_ids = set(temporal_failure_ids or [])
        # 기본 late_bias는 부모에서 받음
        self._default_bias = kwargs.get("late_bias", 0.7)

    def __getitem__(self, idx: int) -> Tuple:
        item = self.items[idx]
        feature_id = item["feature_id"]

        # Layer 1 실패 feature: 전체 시퀀스 커버를 위해 bias 낮춤
        if feature_id in self.temporal_failure_ids:
            orig_bias = self.late_bias
            self.late_bias = 0.3
            result = super().__getitem__(idx)
            self.late_bias = orig_bias
        else:
            result = super().__getitem__(idx)

        return result


# ── Top-K Recall 계산 ─────────────────────────────────────────────────────────

def compute_topk_recall(
    logits: torch.Tensor,
    targets: torch.Tensor,
    k: int,
) -> float:
    """Top-K recall 계산 (배치 단위).

    Args:
        logits: (B, num_classes) 로짓 텐서.
        targets: (B,) GT 레이블.
        k: 후보 수.

    Returns:
        Top-K recall (GT가 상위 K 안에 포함된 비율).
    """
    topk_preds = logits.topk(min(k, logits.size(1)), dim=1).indices  # (B, k)
    match = (topk_preds == targets.unsqueeze(1)).any(dim=1)
    return match.float().mean().item()


# ── 평가 함수 ─────────────────────────────────────────────────────────────────

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    hierarchy_index: Dict,
) -> Dict:
    """Phase 10 모델 평가 (Top-K recall 포함)."""
    model.eval()
    leaf_to_neg = hierarchy_index["leaf_to_negligence"]

    mae_list = []
    feat_correct = a_correct = b_correct = 0
    within_10 = within_20 = 0
    total = 0

    # Top-K 집계용 (feature 기준 top-1, top-3, top-5)
    feat_topk = {1: 0, 3: 0, 5: 0}

    # negligence ±10 coverage (top-3 × top-3 × top-3 조합)
    neg_coverage_10 = 0

    with torch.no_grad():
        for batch in loader:
            (slow_f, fast_f, grp_ids, feat_ids, a_ids, b_ids, neg_a, neg_b) = batch

            slow_f = slow_f.to(device)
            fast_f = fast_f.to(device)
            grp_ids = grp_ids.to(device)

            out = model(slow_f, fast_f, grp_ids)

            logits_feat = out["logits_feature"]      # 마스킹 적용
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

            # negligence coverage (top-3³)
            feat_top3 = logits_feat.cpu().topk(
                min(3, logits_feat.size(1)), dim=1
            ).indices
            a_top3 = logits_a.cpu().topk(
                min(3, logits_a.size(1)), dim=1
            ).indices
            b_top3 = logits_b.cpu().topk(
                min(3, logits_b.size(1)), dim=1
            ).indices

            for i in range(B):
                gt_neg_a = neg_a[i].item()
                covered = False
                for fk in feat_top3[i]:
                    for ak in a_top3[i]:
                        for bk in b_top3[i]:
                            neg = leaf_to_neg.get(
                                (fk.item(), ak.item(), bk.item())
                            )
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
    w_soft: float,
) -> float:
    """한 에폭 학습.

    Args:
        w_soft: Curriculum soft MAE 가중치 (epoch마다 외부에서 결정).
    """
    model.train()

    w_feat = cfg["loss_w_feature"]
    w_a = cfg["loss_w_a"]
    w_b = cfg["loss_w_b"]
    grad_accum = cfg["grad_accum_steps"]

    total_loss = 0.0
    n_batches = 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        (slow_f, fast_f, grp_ids, feat_ids, a_ids, b_ids, neg_a, neg_b) = batch

        slow_f = slow_f.to(device)
        fast_f = fast_f.to(device)
        grp_ids = grp_ids.to(device)
        feat_ids_dev = feat_ids.to(device)
        a_ids_dev = a_ids.to(device)
        b_ids_dev = b_ids.to(device)
        neg_a_dev = neg_a.float().to(device)

        out = model(slow_f, fast_f, grp_ids)

        # FocalLoss: ignore_index=-1 처리 (유효 샘플만)
        valid_feat = feat_ids_dev != -1
        valid_a = a_ids_dev != -1
        valid_b = b_ids_dev != -1

        loss_feat = (
            focal_feat(
                out["logits_feature_raw"][valid_feat],
                feat_ids_dev[valid_feat],
            )
            if valid_feat.any()
            else torch.tensor(0.0, device=device)
        )
        loss_a = (
            focal_a(
                out["logits_a_raw"][valid_a],
                a_ids_dev[valid_a],
            )
            if valid_a.any()
            else torch.tensor(0.0, device=device)
        )
        loss_b = (
            focal_b(
                out["logits_b_raw"][valid_b],
                b_ids_dev[valid_b],
            )
            if valid_b.any()
            else torch.tensor(0.0, device=device)
        )

        # NaN 조기 감지
        if (
            torch.isnan(loss_feat)
            or torch.isnan(loss_a)
            or torch.isnan(loss_b)
        ):
            logger.error(
                f"NaN detected step={step}: "
                f"feat={loss_feat.item():.4f} a={loss_a.item():.4f} b={loss_b.item():.4f}"
            )
            optimizer.zero_grad()
            continue

        # Curriculum soft MAE
        loss_soft = torch.tensor(0.0, device=device)
        if w_soft > 0 and hasattr(model, "neg_a_table") and model.neg_a_table is not None:
            feat_probs = out["feat_probs"]                           # (B, num_feat)
            a_probs = out["a_probs"]                                 # (B, num_a)
            # 유효 셀만 사용 (neg_a_table==0인 셀은 마스킹)
            table = model.neg_a_table                                # (num_feat, num_a)
            valid_mask = (table > 0).float()                        # NaN 방지
            masked_table = table * valid_mask
            expected_neg_row = feat_probs @ masked_table             # (B, num_a)
            expected_neg_a = (expected_neg_row * a_probs).sum(dim=1)  # (B,)
            if not torch.isnan(expected_neg_a).any():
                loss_soft = F.l1_loss(expected_neg_a, neg_a_dev)

        loss = (
            w_feat * loss_feat + w_a * loss_a + w_b * loss_b
            + w_soft * loss_soft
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
            logger.info(
                f"  Epoch {epoch} [{step+1}/{len(loader)}] "
                f"loss={avg:.4f} soft_mae={loss_soft.item():.4f} "
                f"w_soft={w_soft:.3f}"
            )

    return total_loss / max(n_batches, 1)


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 10: HITL Top-K 학습")
    parser.add_argument("--debug", action="store_true",
                        help="디버그 모드 (100샘플, 3 epoch)")
    parser.add_argument("--split", default="Training",
                        choices=["Training", "Validation"])
    args = parser.parse_args()

    set_seed(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    cfg = CONFIG.copy()
    if args.debug:
        cfg["epochs"] = 3
        cfg["freeze_epochs"] = 0
        cfg["backbone_warmup_epochs"] = 1
        cfg["patience"] = 999
        logger.info("디버그 모드: 100샘플, 3 epoch")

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

    # Layer 1 실패 feature ID 추출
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

    # feature 분포 로깅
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
    logger.info("[Step 5] DataLoader 구성 (VideoHierarchicalDatasetV10)")

    train_ds = VideoHierarchicalDatasetV10(
        train_items,
        temporal_failure_ids=temporal_fail_ids,
        t_slow=cfg["t_slow"],
        t_fast=cfg["t_fast"],
        slow_size=cfg["slow_size"],
        fast_size=cfg["fast_size"],
        late_bias=0.7,
        augment=True,
    )
    val_ds = VideoHierarchicalDataset(
        val_items,
        t_slow=cfg["t_slow"],
        t_fast=cfg["t_fast"],
        slow_size=cfg["slow_size"],
        fast_size=cfg["fast_size"],
        late_bias=0.7,
        augment=False,
    )

    # feature 기반 오버샘플링 가중치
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
        train_items,
        num_classes=h_index["num_features"],
        gamma=cfg["focal_gamma"],
        alpha_cap=cfg["focal_alpha_cap"],
        id_key="feature_id",
    ).to(device)
    focal_a = build_focal_loss_from_items(
        train_items,
        num_classes=h_index["num_a_progress"],
        gamma=cfg["focal_gamma"],
        alpha_cap=cfg["focal_alpha_cap"],
        id_key="a_progress_id",
    ).to(device)
    focal_b = build_focal_loss_from_items(
        train_items,
        num_classes=h_index["num_b_progress"],
        gamma=cfg["focal_gamma"],
        alpha_cap=cfg["focal_alpha_cap"],
        id_key="b_progress_id",
    ).to(device)

    # ── 모델 초기화 ────────────────────────────────────────────────────
    logger.info("[Step 6] 모델 초기화 (SlowFastHierarchicalClassifier)")
    model = SlowFastHierarchicalClassifier(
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
    ).to(device)

    # Phase 8 체크포인트 warm-start
    resume_path = cfg.get("resume_ckpt")
    if resume_path and Path(resume_path).exists():
        logger.info(f"  warm-start: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(
            ckpt["model_state"], strict=False
        )
        if missing:
            logger.warning(f"  missing keys: {missing[:5]}")
        if unexpected:
            logger.warning(f"  unexpected keys: {unexpected[:5]}")
        logger.info("  ✓ Phase 8 가중치 로드 완료")
    else:
        logger.warning(f"  warm-start 체크포인트 없음: {resume_path}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  총 파라미터: {total_params:,} | 학습 가능: {trainable_params:,}")

    # ── Optimizer ──────────────────────────────────────────────────────
    def make_optimizer() -> torch.optim.Adam:
        """backbone warmup: lr=0 시작 → 점진 증가."""
        model.unfreeze_backbone()
        head_params = (
            list(model.head_a.parameters()) +
            list(model.head_b.parameters()) +
            list(model.head_c.parameters()) +
            list(model.group_embed.parameters()) +
            list(model.feature_embed.parameters())
        )
        backbone_params = (
            list(model.slow_pathway.parameters()) +
            list(model.fast_pathway.parameters())
        )
        return torch.optim.Adam(
            [
                {"params": backbone_params, "lr": 0.0},
                {"params": head_params, "lr": cfg["lr_head"]},
            ],
            weight_decay=cfg["weight_decay"],
        )

    def update_backbone_lr(optimizer: torch.optim.Adam, epoch: int) -> None:
        """warm-start이므로 freeze 없이 처음부터 warmup."""
        warmup_ep = cfg["backbone_warmup_epochs"]
        if epoch <= warmup_ep:
            ratio = epoch / warmup_ep
            optimizer.param_groups[0]["lr"] = cfg["lr_backbone"] * ratio
        else:
            optimizer.param_groups[0]["lr"] = cfg["lr_backbone"]

    # ── 학습 루프 ──────────────────────────────────────────────────────
    logger.info("[Step 7] 학습 시작")
    # 각 지표별 best 초기값 (0에서 시작해 Ep1부터 저장)
    best_top3_recall = 0.0
    best_neg_cov10   = 0.0
    best_feat_acc    = 0.0
    best_mae         = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []
    optimizer = make_optimizer()
    prev_feat_acc = 0.0  # Curriculum soft MAE용

    ckpt_dir = Path(cfg["checkpoint_dir"])

    def _save_ckpt(filename: str, tag: str, epoch: int, metric_val: float) -> None:
        """지표 best 갱신 시 체크포인트 저장."""
        path = ckpt_dir / filename
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_metrics": val_metrics,
            "config": cfg,
        }, str(path))
        logger.info(f"  ✓ [{tag}] best 저장 → {filename} ({metric_val:.4f})")

    for epoch in range(1, cfg["epochs"] + 1):
        update_backbone_lr(optimizer, epoch)
        backbone_lr = optimizer.param_groups[0]["lr"]
        logger.info(f"  backbone lr: {backbone_lr:.2e}")

        # Curriculum soft MAE 가중치 결정 (직전 epoch의 feat_acc 기반)
        w_soft = get_soft_mae_weight(prev_feat_acc, cfg)
        if w_soft > 0:
            logger.info(f"  [Curriculum] soft_mae 활성화: w_soft={w_soft:.3f} "
                        f"(feat_acc={prev_feat_acc:.3f})")

        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device, cfg, epoch,
            focal_feat=focal_feat,
            focal_a=focal_a,
            focal_b=focal_b,
            w_soft=w_soft,
        )
        val_metrics = evaluate(model, val_loader, device, h_index)
        elapsed = time.time() - t0

        prev_feat_acc = val_metrics.get("feature_acc", 0.0)

        logger.info(
            f"Epoch {epoch}/{cfg['epochs']} | loss={train_loss:.4f} | "
            f"MAE={val_metrics['mae']:.2f} | "
            f"feat_acc={val_metrics['feature_acc']:.4f} | "
            f"a_acc={val_metrics['a_acc']:.4f} | "
            f"b_acc={val_metrics['b_acc']:.4f} | "
            f"feat_top3={val_metrics['feat_top3_recall']:.4f} | "
            f"neg_cov10={val_metrics['neg_coverage_10_top3']:.4f} | "
            f"time={elapsed:.1f}s"
        )

        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        # 지표별 best 갱신 — 하나라도 갱신 시 저장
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
    # feat_top3 best 파일 기준으로 최종 평가 (없으면 현재 모델 그대로 평가)
    logger.info("[Step 8] 최종 평가 (best_feat_top3 checkpoint 기준)")
    best_ckpt_path = ckpt_dir / "best_feat_top3.pt"
    if best_ckpt_path.exists():
        ckpt = torch.load(
            str(best_ckpt_path),
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(ckpt["model_state"])
        logger.info(f"  best_feat_top3.pt 로드 완료 (epoch={ckpt.get('epoch', '?')})")
    else:
        logger.warning("  best_feat_top3.pt 없음 — 현재 모델 상태로 평가")

    final_metrics = evaluate(model, val_loader, device, h_index)
    final_metrics["best_epoch"] = best_epoch
    final_metrics["random_baseline_mae"] = 27.0
    final_metrics["phase9_baseline_mae"] = 33.63
    final_metrics["phase9_feat_top3_recall"] = 0.75   # Phase 8 측정값 (기준점)
    final_metrics["phase9_neg_coverage_10"] = 0.742   # Phase 8 측정값

    print("\n" + "=" * 70)
    print("=== Phase 10-3 최종 평가 결과 ===")
    print(f"  MAE (negligence_A):     {final_metrics['mae']:.4f}  "
          f"(Phase 9={33.63:.2f} / random={27.0:.1f})")
    print(f"  Feature 분류 정확도:    {final_metrics['feature_acc']:.4f}")
    print(f"  A 움직임 정확도:        {final_metrics['a_acc']:.4f}")
    print(f"  B 움직임 정확도:        {final_metrics['b_acc']:.4f}")
    print(f"  Feature Top-3 Recall:   {final_metrics['feat_top3_recall']:.4f}  "
          f"(Phase 8 기준 ~0.75)")
    print(f"  Feature Top-5 Recall:   {final_metrics['feat_top5_recall']:.4f}")
    print(f"  Neg ±10 Coverage(top3): {final_metrics['neg_coverage_10_top3']:.4f}  "
          f"(Phase 8=0.742)")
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
