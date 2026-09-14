"""Phase 9: Motion-Aware SlowFast 학습 파이프라인.

Phase 8 대비 변경사항:
    1. MotionAwareDataset (video_dataset_v3): flow .npy 로딩 추가
    2. MotionAwareSlowFast: FlowEncoder branch (2304→2432-dim)
    3. batch unpack: 8-tuple → 10-tuple (flow_f, depth_f 추가)
    4. model.forward에 flow_frames 전달
    5. make_optimizer: flow_encoder를 head lr 그룹에 포함

Phase 9-A 설정 (기본):
    use_flow=True, use_depth=False, flow_dir 지정

Phase 9-B 전환 시:
    use_depth=True, depth_dir 지정 (CONFIG만 변경)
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

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_loader import load_dataset
from src.data.video_dataset_v2 import (
    compute_sample_weights_v2,
    filter_valid_samples_v2,
)
from src.data.video_dataset_v3 import MotionAwareDataset
from src.models.motion_aware_slowfast import MotionAwareSlowFast
from src.models.slowfast_classifier import build_hierarchy_index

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
    "checkpoint_dir": "/data/cyclamen/repos/202609/outputs/checkpoints/phase9_car",
    "eval_json": "/data/cyclamen/repos/202609/outputs/phase9_car_eval.json",
    "history_json": "/data/cyclamen/repos/202609/outputs/phase9_car_history.json",
    # 사고 객체 필터
    "object_id": 0,  # 0=차대차
    # Phase 9 추가 설정
    "use_flow": True,
    "use_depth": False,  # Phase 9-B에서 True로 변경
    "flow_dir": "/data/cyclamen/repos/202609/outputs/flow",
    "depth_dir": None,   # Phase 9-B에서 경로 지정
    "flow_size": 48,
    "depth_size": 56,
    "flow_dim": 128,
    "depth_dim": 64,
    # 모델 하이퍼파라미터 (Phase 8과 동일)
    "t_slow": 8,
    "t_fast": 32,
    "slow_size": 224,
    "fast_size": 96,
    "group_embed_dim": 32,
    "feature_embed_dim": 64,
    "dropout": 0.3,
    # 학습 (Phase 8과 동일)
    "epochs": 40,
    "freeze_epochs": 7,
    "backbone_warmup_epochs": 3,
    "batch_size": 2,
    "grad_accum_steps": 4,
    "lr_head": 1e-3,
    "lr_backbone": 5e-5,
    "weight_decay": 1e-4,
    "val_ratio": 0.2,
    "num_workers": 2,
    "patience": 7,
    # 손실 가중치
    "loss_w_feature": 1.0,
    "loss_w_a": 1.0,
    "loss_w_b": 1.0,
    "loss_w_soft_mae": 0.0,  # NaN 디버깅: soft MAE 임시 비활성화
    # 재현성
    "seed": 42,
}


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


# ── 평가 함수 ─────────────────────────────────────────────────────────────────

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    hierarchy_index: Dict,
    use_flow: bool = True,
    use_depth: bool = False,
) -> Dict:
    """Phase 9 모델 평가."""
    model.eval()
    leaf_to_neg = hierarchy_index["leaf_to_negligence"]

    mae_list = []
    feat_correct = a_correct = b_correct = 0
    within_10 = within_20 = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            (slow_f, fast_f, flow_f, depth_f,
             grp_ids, feat_ids, a_ids, b_ids, neg_a, neg_b) = batch

            slow_f = slow_f.to(device)
            fast_f = fast_f.to(device)
            grp_ids = grp_ids.to(device)
            flow_f_dev = flow_f.to(device) if use_flow else None
            depth_f_dev = depth_f.to(device) if use_depth else None

            out = model(
                slow_f, fast_f, grp_ids,
                flow_frames=flow_f_dev,
                depth_frames=depth_f_dev,
            )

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
    """한 에폭 학습."""
    model.train()
    ce = nn.CrossEntropyLoss(ignore_index=-1)

    w_feat = cfg["loss_w_feature"]
    w_a = cfg["loss_w_a"]
    w_b = cfg["loss_w_b"]
    w_soft = cfg["loss_w_soft_mae"]
    grad_accum = cfg["grad_accum_steps"]
    use_flow = cfg["use_flow"]
    use_depth = cfg["use_depth"]

    total_loss = 0.0
    n_batches = 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        (slow_f, fast_f, flow_f, depth_f,
         grp_ids, feat_ids, a_ids, b_ids, neg_a, neg_b) = batch

        slow_f = slow_f.to(device)
        fast_f = fast_f.to(device)
        grp_ids = grp_ids.to(device)
        feat_ids_dev = feat_ids.to(device)
        a_ids_dev = a_ids.to(device)
        b_ids_dev = b_ids.to(device)
        neg_a_dev = neg_a.float().to(device)
        flow_f_dev = flow_f.to(device) if use_flow else None
        depth_f_dev = depth_f.to(device) if use_depth else None

        out = model(
            slow_f, fast_f, grp_ids,
            flow_frames=flow_f_dev,
            depth_frames=depth_f_dev,
        )

        loss_feat = ce(out["logits_feature_raw"], feat_ids_dev)
        loss_a = ce(out["logits_a_raw"], a_ids_dev)
        loss_b = ce(out["logits_b_raw"], b_ids_dev)

        # NaN 조기 감지
        if torch.isnan(loss_feat) or torch.isnan(loss_a) or torch.isnan(loss_b):
            logger.error(
                f"NaN detected at step {step}: "
                f"loss_feat={loss_feat.item():.4f} "
                f"loss_a={loss_a.item():.4f} "
                f"loss_b={loss_b.item():.4f} "
                f"feat_ids={feat_ids_dev[:4].tolist()} "
                f"a_ids={a_ids_dev[:4].tolist()} "
                f"logits_feat_max={out['logits_feature_raw'].abs().max().item():.2f} "
                f"flow_max={flow_f.abs().max().item():.4f}"
            )
            optimizer.zero_grad()
            continue

        loss_soft = torch.tensor(0.0, device=device)
        if w_soft > 0 and model.neg_a_table is not None:
            feat_probs = out["feat_probs"]
            a_probs = out["a_probs"]
            expected_neg_row = feat_probs @ model.neg_a_table
            expected_neg_a = (expected_neg_row * a_probs).sum(dim=1)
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
    parser = argparse.ArgumentParser(description="Phase 9: Motion-Aware SlowFast")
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
        cfg["freeze_epochs"] = 1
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

    # ── Train/Val 분할 ─────────────────────────────────────────────────
    logger.info("[Step 4] Train/Val 분할")
    train_items, val_items = _stratified_split(
        items, val_ratio=cfg["val_ratio"], seed=cfg["seed"]
    )
    logger.info(f"  Train: {len(train_items)}, Val: {len(val_items)}")

    # ── DataLoader 구성 ────────────────────────────────────────────────
    logger.info("[Step 5] DataLoader 구성 (MotionAwareDataset)")
    t_flow = cfg["t_fast"] - 1  # 31

    train_ds = MotionAwareDataset(
        train_items,
        flow_dir=cfg["flow_dir"] if cfg["use_flow"] else None,
        depth_dir=cfg["depth_dir"] if cfg["use_depth"] else None,
        t_flow=t_flow,
        flow_size=cfg["flow_size"],
        depth_size=cfg["depth_size"],
        t_slow=cfg["t_slow"],
        t_fast=cfg["t_fast"],
        slow_size=cfg["slow_size"],
        fast_size=cfg["fast_size"],
        late_bias=0.7,
        augment=True,
    )
    val_ds = MotionAwareDataset(
        val_items,
        flow_dir=cfg["flow_dir"] if cfg["use_flow"] else None,
        depth_dir=cfg["depth_dir"] if cfg["use_depth"] else None,
        t_flow=t_flow,
        flow_size=cfg["flow_size"],
        depth_size=cfg["depth_size"],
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
    logger.info("[Step 6] 모델 초기화 (MotionAwareSlowFast)")
    model = MotionAwareSlowFast(
        use_flow=cfg["use_flow"],
        use_depth=cfg["use_depth"],
        flow_dim=cfg["flow_dim"],
        depth_dim=cfg["depth_dim"],
        # SlowFastHierarchicalClassifier 파라미터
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

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  총 파라미터: {total_params:,} | 학습 가능: {trainable_params:,}")

    # ── Optimizer ──────────────────────────────────────────────────────
    def make_optimizer(freeze_backbone: bool) -> torch.optim.Adam:
        if freeze_backbone:
            model.freeze_backbone()
            params = [p for p in model.parameters() if p.requires_grad]
            return torch.optim.Adam(
                params, lr=cfg["lr_head"], weight_decay=cfg["weight_decay"]
            )
        else:
            model.unfreeze_backbone()
            # flow_encoder는 head와 동일 lr 그룹 (backbone warmup 불필요)
            head_params = (
                list(model.head_a.parameters()) +
                list(model.head_b.parameters()) +
                list(model.head_c.parameters()) +
                list(model.group_embed.parameters()) +
                list(model.feature_embed.parameters())
            )
            if cfg["use_flow"]:
                head_params += list(model.flow_encoder.parameters())
            if cfg["use_depth"]:
                head_params += list(model._depth_conv.parameters())

            return torch.optim.Adam(
                [
                    {"params": list(model.slow_pathway.parameters()) +
                               list(model.fast_pathway.parameters()),
                     "lr": 0.0},
                    {"params": head_params, "lr": cfg["lr_head"]},
                ],
                weight_decay=cfg["weight_decay"],
            )

    def update_backbone_lr(optimizer: torch.optim.Adam, epoch: int) -> None:
        freeze_ep = cfg["freeze_epochs"]
        warmup_ep = cfg["backbone_warmup_epochs"]
        if freeze_ep < epoch <= freeze_ep + warmup_ep:
            ratio = (epoch - freeze_ep) / warmup_ep
            optimizer.param_groups[0]["lr"] = cfg["lr_backbone"] * ratio
        elif epoch > freeze_ep + warmup_ep:
            optimizer.param_groups[0]["lr"] = cfg["lr_backbone"]

    # ── 학습 루프 ──────────────────────────────────────────────────────
    logger.info("[Step 7] 학습 시작")
    best_mae = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []
    optimizer = make_optimizer(freeze_backbone=True)
    ckpt_name = "phase9_best.pt"

    for epoch in range(1, cfg["epochs"] + 1):
        if epoch == cfg["freeze_epochs"] + 1:
            logger.info(f"  → Epoch {epoch}: 백본 해제 (backbone warmup 시작)")
            optimizer = make_optimizer(freeze_backbone=False)

        if epoch > cfg["freeze_epochs"]:
            update_backbone_lr(optimizer, epoch)
            backbone_lr = optimizer.param_groups[0]["lr"]
            logger.info(f"  backbone lr: {backbone_lr:.2e}")

        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device, cfg, epoch)
        val_metrics = evaluate(
            model, val_loader, device, h_index,
            use_flow=cfg["use_flow"], use_depth=cfg["use_depth"],
        )
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch}/{cfg['epochs']} | loss={train_loss:.4f} | "
            f"MAE={val_metrics['mae']:.2f} | "
            f"feat_acc={val_metrics['feature_acc']:.4f} | "
            f"a_acc={val_metrics['a_acc']:.4f} | "
            f"b_acc={val_metrics['b_acc']:.4f} | "
            f"time={elapsed:.1f}s"
        )

        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        val_mae = val_metrics["mae"]
        if val_mae < best_mae:
            best_mae = val_mae
            best_epoch = epoch
            patience_counter = 0
            ckpt_path = Path(cfg["checkpoint_dir"]) / ckpt_name
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_mae": val_mae,
                "config": cfg,
            }, str(ckpt_path))
            logger.info(f"  ✓ Best checkpoint 저장 (MAE={val_mae:.2f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg["patience"]:
                logger.info(f"  Early stopping (patience={cfg['patience']})")
                break

    # ── 최종 평가 ──────────────────────────────────────────────────────
    logger.info("[Step 8] 최종 평가 (best checkpoint)")
    ckpt = torch.load(
        str(Path(cfg["checkpoint_dir"]) / ckpt_name),
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(ckpt["model_state"])

    final_metrics = evaluate(
        model, val_loader, device, h_index,
        use_flow=cfg["use_flow"], use_depth=cfg["use_depth"],
    )
    final_metrics["best_epoch"] = best_epoch
    final_metrics["random_baseline_mae"] = 27.0
    final_metrics["phase8_baseline_mae"] = 32.18

    print("\n" + "=" * 70)
    print("=== Phase 9 최종 평가 결과 (Motion-Aware SlowFast) ===")
    print(f"  MAE (negligence_A): {final_metrics['mae']:.4f}  "
          f"(Phase 8 baseline=32.18 / random baseline=27.0)")
    print(f"  Feature 분류 정확도: {final_metrics['feature_acc']:.4f}")
    print(f"  A progress 정확도:  {final_metrics['a_acc']:.4f}")
    print(f"  B progress 정확도:  {final_metrics['b_acc']:.4f}")
    print(f"  ±10 이내 정확도:    {final_metrics['within_10']:.4f}")
    print(f"  ±20 이내 정확도:    {final_metrics['within_20']:.4f}")
    print("=" * 70)

    with open(cfg["eval_json"], "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2, ensure_ascii=False)
    with open(cfg["history_json"], "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    logger.info(f"✓ 결과 저장: {cfg['eval_json']}")
    logger.info(f"✓ 학습 이력: {cfg['history_json']}")


if __name__ == "__main__":
    main()
