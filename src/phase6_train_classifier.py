"""Phase 6: 영상 기반 Leaf 분류 모델 학습 및 평가.

영상 프레임 → EfficientNet-B2 → 그룹 내 leaf index 분류
→ leaf["negligence_A/B"] 직접 참조 → MAE 평가.

실행:
    python -u src/phase6_train_classifier.py --config configs/base.yaml
    python -u src/phase6_train_classifier.py --config configs/base.yaml --debug
"""

import argparse
import json
import logging
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

# 로컬 모듈
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data.dataset_loader import load_dataset
from src.data.video_dataset import (
    VideoLeafDataset,
    build_leaf_index,
    compute_sample_weights,
    filter_valid_samples,
)
from src.models.focal_loss import FocalLoss, build_focal_loss  # noqa: F401 (향후 활용)
from src.models.leaf_classifier import LeafClassifier
from src.models.progress_matcher import ProgressMatcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# 재현성
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """재현성을 위한 시드 고정."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 6: Leaf 분류 모델 학습")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="디버그 모드: 100샘플, 3 epoch",
    )
    parser.add_argument("--output-dir", default=None, help="결과 저장 경로")
    parser.add_argument("--checkpoint", default=None, help="재개할 체크포인트 경로")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1, help="gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=3e-4)
    return parser.parse_args()


def load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def stratified_split(
    items: List[Dict],
    val_ratio: float = 0.2,
    seed: int = SEED,
) -> Tuple[List[Dict], List[Dict]]:
    """(group_id, local_leaf_idx) 기준 stratified split.

    Args:
        items: filter_valid_samples() 반환 리스트.
        val_ratio: 검증셋 비율.
        seed: 랜덤 시드.

    Returns:
        (train_items, val_items) 튜플.
    """
    rng = random.Random(seed)
    group_buckets: Dict[int, List[int]] = defaultdict(list)
    for i, item in enumerate(items):
        group_buckets[item["group_id"]].append(i)

    train_idxs, val_idxs = [], []
    for gid, idxs in group_buckets.items():
        rng.shuffle(idxs)
        n_val = max(1, int(len(idxs) * val_ratio))
        val_idxs.extend(idxs[:n_val])
        train_idxs.extend(idxs[n_val:])

    train_items = [items[i] for i in train_idxs]
    val_items = [items[i] for i in val_idxs]
    return train_items, val_items


def train_one_epoch(
    model: LeafClassifier,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion,
    device: torch.device,
    epoch: int,
    grad_accum: int = 1,
) -> float:
    """한 epoch 학습을 수행한다.

    Args:
        model: LeafClassifier 모델.
        loader: 학습 DataLoader.
        optimizer: 옵티마이저.
        criterion: 손실 함수.
        device: 학습 디바이스.
        epoch: 현재 epoch 번호 (로깅용).
        grad_accum: gradient accumulation steps.

    Returns:
        평균 손실값.
    """
    model.train()
    total_loss = 0.0
    n_batches = len(loader)
    optimizer.zero_grad()

    for batch_idx, (frames, group_ids, leaf_idxs, neg_a, neg_b) in enumerate(loader):
        frames = frames.to(device)
        group_ids = group_ids.to(device)
        leaf_idxs = leaf_idxs.to(device)

        logits = model(frames, group_ids)
        loss = criterion(logits, leaf_idxs) / grad_accum
        loss.backward()

        total_loss += loss.item() * grad_accum

        # grad_accum 스텝마다 또는 마지막 배치에서 optimizer step
        if (batch_idx + 1) % grad_accum == 0 or (batch_idx + 1) == n_batches:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        if (batch_idx + 1) % max(1, n_batches // 5) == 0:
            logger.info(
                f"  Epoch {epoch} [{batch_idx+1}/{n_batches}] "
                f"loss={loss.item() * grad_accum:.4f}"
            )

    return total_loss / n_batches


@torch.no_grad()
def evaluate(
    model: LeafClassifier,
    loader: DataLoader,
    leaves: List[Dict],
    index_info: Dict,
    device: torch.device,
) -> Dict:
    """검증셋 평가를 수행한다.

    Args:
        model: LeafClassifier 모델.
        loader: 검증 DataLoader.
        leaves: ProgressMatcher.leaves 리스트.
        index_info: build_leaf_index() 반환값.
        device: 디바이스.

    Returns:
        {
            "mae": float,
            "leaf_accuracy": float,
            "within_10": float,
            "within_20": float,
            "group_mae": Dict[int, float],
        }
    """
    model.eval()
    local_to_global = index_info["local_to_global"]

    all_errors = []
    all_correct_leaf = []
    group_errors: Dict[int, List[float]] = defaultdict(list)

    for frames, group_ids, leaf_idxs, neg_a, neg_b in loader:
        frames = frames.to(device)
        group_ids = group_ids.to(device)

        logits = model(frames, group_ids)
        preds = logits.argmax(dim=1)  # local_leaf_idx 예측

        for i in range(len(group_ids)):
            gid = group_ids[i].item()
            pred_local = preds[i].item()
            gt_local = leaf_idxs[i].item()
            gt_neg_a = neg_a[i].item()

            # 예측 leaf의 negligence_A
            pred_global = local_to_global.get(gid, {}).get(pred_local)
            if pred_global is not None and pred_global < len(leaves):
                pred_neg_a = int(leaves[pred_global]["negligence_A"])
            else:
                pred_neg_a = 50  # fallback

            err = abs(pred_neg_a - gt_neg_a)
            all_errors.append(err)
            all_correct_leaf.append(int(pred_local == gt_local))
            group_errors[gid].append(err)

    mae = float(np.mean(all_errors)) if all_errors else 999.0
    leaf_acc = float(np.mean(all_correct_leaf)) if all_correct_leaf else 0.0
    within_10 = float(np.mean([e <= 10 for e in all_errors])) if all_errors else 0.0
    within_20 = float(np.mean([e <= 20 for e in all_errors])) if all_errors else 0.0
    group_mae = {gid: float(np.mean(errs)) for gid, errs in group_errors.items()}

    return {
        "mae": mae,
        "leaf_accuracy": leaf_acc,
        "within_10": within_10,
        "within_20": within_20,
        "group_mae": group_mae,
    }


def main() -> None:
    args = parse_args()
    set_seed(SEED)

    config = load_config(args.config)
    dataset_cfg = config.get("dataset", {})
    config_refs = config.get("config_refs", {})

    output_dir = Path(args.output_dir) if args.output_dir else Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── 1. 데이터셋 로드 ──────────────────────────────────────────────────────
    print("=" * 70)
    print("Phase 6: Leaf 분류 모델 학습")
    print("=" * 70)
    print("\n[Step 1] 데이터셋 로드 중...")

    samples = load_dataset(
        data_root=dataset_cfg["root"],
        split=dataset_cfg.get("split", "Training"),
        exclude_list=dataset_cfg.get("exclude_list"),
    )
    print(f"  ✓ {len(samples)} 샘플 로드 완료")

    # ── 2. ProgressMatcher 초기화 (leaf 목록 확보) ───────────────────────────
    print("\n[Step 2] ProgressMatcher 초기화 중...")
    matcher = ProgressMatcher(
        hierarchy_path=config_refs["hierarchy"],
        mapping_path=config_refs["mapping"],
    )
    leaves = matcher.leaves
    print(f"  ✓ leaf {len(leaves)}개 파싱 완료")

    # ── 3. Leaf 인덱스 매핑 테이블 구성 ─────────────────────────────────────
    print("\n[Step 3] Leaf 인덱스 매핑 테이블 구성 중...")
    index_info = build_leaf_index(leaves)
    print(f"  ✓ 그룹 수: {index_info['num_groups']}")
    print(f"  ✓ 최대 leaf 수: {index_info['max_leaves_per_group']}")

    # ── 4. 유효 샘플 필터링 ──────────────────────────────────────────────────
    print("\n[Step 4] 유효 샘플 필터링 중...")
    valid_items = filter_valid_samples(samples, leaves, index_info)
    print(f"  ✓ 유효 샘플: {len(valid_items)}")

    if args.debug:
        valid_items = valid_items[:100]
        print(f"  [디버그] {len(valid_items)}개로 제한")

    # ── 5. Train/Val 분할 ─────────────────────────────────────────────────────
    print("\n[Step 5] Train/Val 분할 (stratified, 80:20)...")
    train_items, val_items = stratified_split(valid_items, val_ratio=0.2)
    print(f"  ✓ Train: {len(train_items)}, Val: {len(val_items)}")

    # ── 6. DataLoader 구성 ────────────────────────────────────────────────────
    print("\n[Step 6] DataLoader 구성 중...")
    train_dataset = VideoLeafDataset(
        train_items, index_info, n_frames=16, late_bias=0.7, augment=True
    )
    val_dataset = VideoLeafDataset(
        val_items, index_info, n_frames=16, late_bias=0.7, augment=False
    )

    # WeightedRandomSampler
    sample_weights = compute_sample_weights(train_items)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_items),
        replacement=True,
    )

    num_workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    print(f"  ✓ Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # ── 7. 모델 초기화 ────────────────────────────────────────────────────────
    print("\n[Step 7] 모델 초기화 중...")
    model = LeafClassifier(
        num_groups=index_info["num_groups"],
        max_leaves=index_info["max_leaves_per_group"],
        group_to_leaves=index_info["group_to_leaves"],
        pretrained=True,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  ✓ 전체 파라미터: {total_params:,} / 학습 가능: {trainable:,}")

    # ── 8. 손실 함수 & 옵티마이저 ────────────────────────────────────────────
    # 단순 CrossEntropyLoss 사용 (마스킹된 -1e9 위치는 softmax에서 0이 됨)
    # ignore_index 불필요: 유효한 local_leaf_idx만 label로 들어옴
    criterion = torch.nn.CrossEntropyLoss().to(device)

    epochs = args.epochs or (3 if args.debug else 30)
    freeze_epochs = 1 if args.debug else 5

    # Phase 1: backbone freeze, head만 학습
    model.freeze_backbone()
    optimizer = optim.AdamW(
        [
            {"params": model.group_embed.parameters(), "lr": 1e-3},
            {"params": model.head.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )

    # 체크포인트 재개
    start_epoch = 1
    best_mae = float("inf")
    patience_count = 0
    patience = 5

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt.get("epoch", 1) + 1
        best_mae = ckpt.get("best_mae", float("inf"))
        print(f"  ✓ 체크포인트 로드: epoch {start_epoch-1}, best_mae={best_mae:.4f}")

    # ── 9. 학습 루프 ──────────────────────────────────────────────────────────
    print(f"\n[Step 8] 학습 시작 (총 {epochs} epoch, device={device})")
    history = []

    for epoch in range(start_epoch, epochs + 1):
        # Phase 2: backbone unfreeze (freeze_epochs 이후 한 번만)
        if epoch == freeze_epochs + 1:
            model.unfreeze_backbone()
            # 기존 optimizer의 param_group에 backbone 추가
            optimizer.add_param_group(
                {"params": model.backbone.parameters(), "lr": 3e-5}
            )
            logger.info(f"  [Epoch {epoch}] Backbone unfreeze (lr=3e-5 추가)")

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch,
            grad_accum=args.grad_accum,
        )
        val_metrics = evaluate(model, val_loader, leaves, index_info, device)
        scheduler.step()

        val_mae = val_metrics["mae"]
        logger.info(
            f"Epoch {epoch}/{epochs} | "
            f"loss={train_loss:.4f} | "
            f"MAE={val_mae:.2f} | "
            f"leaf_acc={val_metrics['leaf_accuracy']:.4f} | "
            f"±10={val_metrics['within_10']:.4f}"
        )

        history.append({"epoch": epoch, "loss": train_loss, **val_metrics})

        # 체크포인트 저장
        ckpt_path = ckpt_dir / f"epoch{epoch:03d}_mae{val_mae:.2f}.pt"
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_mae": best_mae,
                "val_metrics": val_metrics,
            },
            ckpt_path,
        )

        if val_mae < best_mae:
            best_mae = val_mae
            patience_count = 0
            best_path = ckpt_dir / "best.pt"
            torch.save({"epoch": epoch, "model": model.state_dict(), "best_mae": best_mae}, best_path)
            logger.info(f"  ✓ Best 갱신: MAE={best_mae:.2f} → {best_path}")
        else:
            patience_count += 1
            if patience_count >= patience and not args.debug:
                logger.info(f"  Early stopping (patience={patience})")
                break

    # ── 10. 최종 평가 ─────────────────────────────────────────────────────────
    print("\n[Step 9] 최종 평가 (best 체크포인트)...")
    best_path = ckpt_dir / "best.pt"
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])

    final_metrics = evaluate(model, val_loader, leaves, index_info, device)

    print("\n" + "=" * 70)
    print("=== Phase 6 최종 평가 결과 ===")
    print(f"  MAE (negligence_A): {final_metrics['mae']:.4f}  (random baseline ≈ 27.0)")
    print(f"  Leaf 분류 정확도:   {final_metrics['leaf_accuracy']:.4f}")
    print(f"  ±10 이내 정확도:   {final_metrics['within_10']:.4f}")
    print(f"  ±20 이내 정확도:   {final_metrics['within_20']:.4f}")
    print("=" * 70)

    # 결과 저장
    eval_path = output_dir / "phase6_eval.json"
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "mae": final_metrics["mae"],
                "leaf_accuracy": final_metrics["leaf_accuracy"],
                "within_10": final_metrics["within_10"],
                "within_20": final_metrics["within_20"],
                "random_baseline_mae": 27.0,
                "best_epoch": ckpt.get("epoch") if best_path.exists() else None,
                "group_mae": {str(k): v for k, v in final_metrics["group_mae"].items()},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n✓ 결과 저장: {eval_path}")

    history_path = output_dir / "phase6_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"✓ 학습 이력: {history_path}")


if __name__ == "__main__":
    main()
