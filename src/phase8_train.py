"""Phase 8: SlowFast + 계층적 헤드 학습 파이프라인 (Soft MAE Loss + Backbone Warmup).

Phase 7 대비 주요 변경:
    1. Soft Embedding (Teacher Forcing 제거):
       - Head B/C conditioning을 GT feature_id 대신 feat_probs @ embedding.weight로 교체
       - train/inference gap 완전 해소 → a/b_acc 개선 기대
    2. Soft MAE Loss 추가:
       - expected_neg_a = (feat_probs @ neg_a_table * a_probs).sum()
       - loss/MAE 괴리 해소 → MAE를 직접 supervision
    3. Backbone Warmup:
       - unfreeze 시 backbone lr 0 → cfg["lr_backbone"]까지 warmup_epochs 동안 점진 증가
       - unfreeze 직후 feat_acc 발산 방지
    4. freeze_epochs: 5 → 7, lr_backbone: 1e-4 → 5e-5

손실 함수:
    L = L_feat + L_a + L_b + λ * L_soft_mae
    (기본값: λ=0.1)
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

# 프로젝트 루트 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_loader import load_dataset
from src.data.video_dataset_v2 import (
    VideoHierarchicalDataset,
    compute_sample_weights_v2,
    filter_valid_samples_v2,
)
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
    "checkpoint_dir": "/data/cyclamen/repos/202609/outputs/checkpoints/phase8_car",
    "eval_json": "/data/cyclamen/repos/202609/outputs/phase8_car_eval.json",
    "history_json": "/data/cyclamen/repos/202609/outputs/phase8_car_history.json",
    # 사고 객체 필터 (None=전체, 0=차대차, 1=차대보행자, 2=차대이륜차, 3=차대자전거)
    "object_id": 0,
    # 모델 하이퍼파라미터
    "t_slow": 8,
    "t_fast": 32,
    "slow_size": 224,
    "fast_size": 96,
    "group_embed_dim": 32,
    "feature_embed_dim": 64,
    "dropout": 0.3,
    # 학습
    "epochs": 40,
    "freeze_epochs": 7,             # Phase 7(5) → 7: head 충분히 수렴 후 해제
    "backbone_warmup_epochs": 3,    # unfreeze 직후 backbone lr warmup
    "batch_size": 2,
    "grad_accum_steps": 4,          # effective batch = 8
    "lr_head": 1e-3,
    "lr_backbone": 5e-5,            # Phase 7(1e-4) → 절반: unfreeze 발산 방지
    "weight_decay": 1e-4,
    "val_ratio": 0.2,
    "num_workers": 2,
    "patience": 7,                  # Phase 7(5) → 7: 더 오래 기다림
    # 손실 가중치
    "loss_w_feature": 1.0,
    "loss_w_a": 1.0,
    "loss_w_b": 1.0,
    "loss_w_soft_mae": 0.1,         # soft MAE loss 가중치
    # 재현성
    "seed": 42,
}


# ── 유틸리티 ──────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    """재현성을 위한 시드 고정."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _stratified_split(
    items: List[Dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """group_id 기준 stratified train/val 분할 (sklearn 불필요).

    Args:
        items: 샘플 딕셔너리 리스트. 각 요소에 "group_id" 키 필요.
        val_ratio: 검증 셋 비율.
        seed: 랜덤 시드.

    Returns:
        (train_items, val_items) 튜플.
    """
    rng = np.random.RandomState(seed)

    from collections import defaultdict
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

    train_items = [items[i] for i in train_idx]
    val_items = [items[i] for i in val_idx]
    return train_items, val_items


def predict_negligence(
    feature_id: int,
    a_pred: int,
    b_pred: int,
    leaf_to_negligence: Dict,
) -> Tuple[int, int]:
    """예측 feature/a/b progress → negligence_A/B 변환."""
    neg = leaf_to_negligence.get((feature_id, a_pred, b_pred))
    if neg is None:
        return 50, 50  # 매핑 실패 시 중간값
    return neg


# ── 평가 함수 ─────────────────────────────────────────────────────────────────

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    hierarchy_index: Dict,
) -> Dict:
    """모델 평가.

    Phase 8: teacher forcing 없이 항상 soft embedding 추론.

    Args:
        model: SlowFastHierarchicalClassifier.
        loader: 검증 DataLoader.
        device: 연산 디바이스.
        hierarchy_index: 계층 인덱스.

    Returns:
        {mae, feature_acc, a_acc, b_acc, within_10, within_20}
    """
    model.eval()
    leaf_to_neg = hierarchy_index["leaf_to_negligence"]

    mae_list = []
    feat_correct = a_correct = b_correct = 0
    within_10 = within_20 = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            (slow_f, fast_f, grp_ids, feat_ids,
             a_ids, b_ids, neg_a, neg_b) = batch

            slow_f = slow_f.to(device)
            fast_f = fast_f.to(device)
            grp_ids = grp_ids.to(device)

            out = model(slow_f, fast_f, grp_ids)

            feat_pred = out["logits_feature"].argmax(dim=1).cpu()
            a_pred = out["logits_a"].argmax(dim=1).cpu()
            b_pred = out["logits_b"].argmax(dim=1).cpu()

            B = slow_f.size(0)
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
) -> float:
    """한 에폭 학습.

    Returns:
        평균 학습 손실.
    """
    model.train()
    ce = nn.CrossEntropyLoss(ignore_index=-1)

    w_feat = cfg["loss_w_feature"]
    w_a = cfg["loss_w_a"]
    w_b = cfg["loss_w_b"]
    w_soft = cfg["loss_w_soft_mae"]
    grad_accum = cfg["grad_accum_steps"]

    total_loss = 0.0
    n_batches = 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        (slow_f, fast_f, grp_ids, feat_ids,
         a_ids, b_ids, neg_a, neg_b) = batch

        slow_f = slow_f.to(device)
        fast_f = fast_f.to(device)
        grp_ids = grp_ids.to(device)
        feat_ids_dev = feat_ids.to(device)
        a_ids_dev = a_ids.to(device)
        b_ids_dev = b_ids.to(device)
        neg_a_dev = neg_a.float().to(device)

        # soft embedding으로 forward (teacher forcing 없음)
        out = model(slow_f, fast_f, grp_ids)

        # CE loss 3개 (마스킹 없는 raw logits 사용)
        loss_feat = ce(out["logits_feature_raw"], feat_ids_dev)
        loss_a = ce(out["logits_a_raw"], a_ids_dev)
        loss_b = ce(out["logits_b_raw"], b_ids_dev)

        # soft MAE loss: expected negligence를 미분 가능하게 계산
        loss_soft = torch.tensor(0.0, device=device)
        if w_soft > 0 and model.neg_a_table is not None:
            feat_probs = out["feat_probs"]                         # (B, num_f)
            a_probs = out["a_probs"]                               # (B, num_a)
            # feature별 a_progress 가중 negligence table: (B, num_a)
            expected_neg_row = feat_probs @ model.neg_a_table      # (B, num_a)
            expected_neg_a = (expected_neg_row * a_probs).sum(dim=1)  # (B,)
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
                f"loss={avg:.4f} soft_mae={loss_soft.item():.4f}"
            )

    return total_loss / max(n_batches, 1)


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8: SlowFast + Soft MAE Loss")
    parser.add_argument("--debug", action="store_true",
                        help="디버그 모드 (100샘플, 3 epoch)")
    parser.add_argument("--split", default="Training",
                        choices=["Training", "Validation"])
    args = parser.parse_args()

    set_seed(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── 설정 ──────────────────────────────────────────────────────────
    cfg = CONFIG.copy()
    if args.debug:
        cfg["epochs"] = 3
        cfg["freeze_epochs"] = 1
        cfg["backbone_warmup_epochs"] = 1
        cfg["patience"] = 999
        logger.info("디버그 모드: 100샘플, 3 epoch")

    # ── 경로 ──────────────────────────────────────────────────────────
    Path(cfg["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)

    # ── 매핑/계층 로드 ─────────────────────────────────────────────────
    logger.info("[Step 1] mapping/hierarchy 로드")
    with open(cfg["mapping_path"], encoding="utf-8") as f:
        mapping = json.load(f)
    with open(cfg["hierarchy_path"], encoding="utf-8") as f:
        hierarchy = json.load(f)

    h_index = build_hierarchy_index(hierarchy, mapping)
    logger.info(
        f"  그룹 수: {h_index['num_groups']}, "
        f"feature: {h_index['num_features']}, "
        f"a_progress: {h_index['num_a_progress']}, "
        f"b_progress: {h_index['num_b_progress']}"
    )

    # ── 데이터셋 로드 ──────────────────────────────────────────────────
    logger.info("[Step 2] 데이터셋 로드")
    samples = load_dataset(
        cfg["dataset_root"],
        split=args.split,
        cache=True,
    )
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

    # ── Train/Val 분할 ─────────────────────────────────────────────────
    logger.info("[Step 4] Train/Val 분할")
    train_items, val_items = _stratified_split(
        items, val_ratio=cfg["val_ratio"], seed=cfg["seed"]
    )
    logger.info(f"  Train: {len(train_items)}, Val: {len(val_items)}")

    # ── DataLoader 구성 ────────────────────────────────────────────────
    train_ds = VideoHierarchicalDataset(
        train_items,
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

    weights = compute_sample_weights_v2(train_items)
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

    # ── 모델 초기화 ────────────────────────────────────────────────────
    logger.info("[Step 5] 모델 초기화")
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
        leaf_to_negligence=h_index["leaf_to_negligence"],  # soft MAE table용
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  총 파라미터: {total_params:,} | 학습 가능: {trainable_params:,}")

    # ── Optimizer (backbone warmup 지원) ───────────────────────────────
    def make_optimizer(freeze_backbone: bool) -> torch.optim.Adam:
        if freeze_backbone:
            model.freeze_backbone()
            params = [p for p in model.parameters() if p.requires_grad]
            return torch.optim.Adam(
                params, lr=cfg["lr_head"], weight_decay=cfg["weight_decay"]
            )
        else:
            model.unfreeze_backbone()
            return torch.optim.Adam(
                [
                    # backbone: warmup 시작 시 lr=0
                    {"params": list(model.slow_pathway.parameters()) +
                               list(model.fast_pathway.parameters()),
                     "lr": 0.0},
                    {"params": list(model.head_a.parameters()) +
                               list(model.head_b.parameters()) +
                               list(model.head_c.parameters()) +
                               list(model.group_embed.parameters()) +
                               list(model.feature_embed.parameters()),
                     "lr": cfg["lr_head"]},
                ],
                weight_decay=cfg["weight_decay"],
            )

    def update_backbone_lr(optimizer: torch.optim.Adam, epoch: int) -> None:
        """Backbone warmup lr 갱신."""
        freeze_ep = cfg["freeze_epochs"]
        warmup_ep = cfg["backbone_warmup_epochs"]
        if freeze_ep < epoch <= freeze_ep + warmup_ep:
            ratio = (epoch - freeze_ep) / warmup_ep
            optimizer.param_groups[0]["lr"] = cfg["lr_backbone"] * ratio
        elif epoch > freeze_ep + warmup_ep:
            optimizer.param_groups[0]["lr"] = cfg["lr_backbone"]

    # ── 학습 루프 ──────────────────────────────────────────────────────
    logger.info("[Step 6] 학습 시작")
    best_mae = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []
    optimizer = make_optimizer(freeze_backbone=True)

    for epoch in range(1, cfg["epochs"] + 1):
        # 백본 동결/해제 전환
        if epoch == cfg["freeze_epochs"] + 1:
            logger.info(f"  → Epoch {epoch}: 백본 해제 (backbone warmup 시작)")
            optimizer = make_optimizer(freeze_backbone=False)

        # backbone warmup lr 갱신
        if epoch > cfg["freeze_epochs"]:
            update_backbone_lr(optimizer, epoch)
            backbone_lr = optimizer.param_groups[0]["lr"]
            logger.info(f"  backbone lr: {backbone_lr:.2e}")

        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device, cfg, epoch)
        val_metrics = evaluate(model, val_loader, device, h_index)
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch}/{cfg['epochs']} | loss={train_loss:.4f} | "
            f"MAE={val_metrics['mae']:.2f} | "
            f"feat_acc={val_metrics['feature_acc']:.4f} | "
            f"a_acc={val_metrics['a_acc']:.4f} | "
            f"b_acc={val_metrics['b_acc']:.4f} | "
            f"time={elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics,
        })

        # 체크포인트 저장
        val_mae = val_metrics["mae"]
        if val_mae < best_mae:
            best_mae = val_mae
            best_epoch = epoch
            patience_counter = 0
            ckpt_path = Path(cfg["checkpoint_dir"]) / "phase8_best.pt"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_mae": val_mae,
            }, str(ckpt_path))
            logger.info(f"  ✓ Best checkpoint 저장 (MAE={val_mae:.2f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg["patience"]:
                logger.info(f"  Early stopping (patience={cfg['patience']})")
                break

    # ── 최종 평가 ──────────────────────────────────────────────────────
    logger.info("[Step 7] 최종 평가 (best checkpoint)")
    ckpt = torch.load(
        str(Path(cfg["checkpoint_dir"]) / "phase8_best.pt"),
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(ckpt["model_state"])

    final_metrics = evaluate(model, val_loader, device, h_index)
    final_metrics["best_epoch"] = best_epoch
    final_metrics["random_baseline_mae"] = 27.0

    print("\n" + "=" * 70)
    print("=== Phase 8 최종 평가 결과 ===")
    print(f"  MAE (negligence_A): {final_metrics['mae']:.4f}  "
          f"(random baseline ≈ 27.0)")
    print(f"  Feature 분류 정확도: {final_metrics['feature_acc']:.4f}")
    print(f"  A progress 정확도:  {final_metrics['a_acc']:.4f}")
    print(f"  B progress 정확도:  {final_metrics['b_acc']:.4f}")
    print(f"  ±10 이내 정확도:    {final_metrics['within_10']:.4f}")
    print(f"  ±20 이내 정확도:    {final_metrics['within_20']:.4f}")
    print("=" * 70)

    # 결과 저장
    with open(cfg["eval_json"], "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2, ensure_ascii=False)
    with open(cfg["history_json"], "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    logger.info(f"✓ 결과 저장: {cfg['eval_json']}")
    logger.info(f"✓ 학습 이력: {cfg['history_json']}")


if __name__ == "__main__":
    main()
