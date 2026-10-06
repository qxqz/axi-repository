"""Phase 20: neg_a 직접 14-class 분류 Head 학습.

Phase14 checkpoint의 backbone + head_a/b/c를 freeze하고,
새로 추가한 head_neg(14-class)만 학습한다.

neg_a 유니크 값: [0, 10, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]
"""

import argparse
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_loader import load_dataset
from src.data.video_dataset_v2 import (
    VideoHierarchicalDataset,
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

# neg_a 14개 유니크 값 → bin index
NEG_BINS = [0, 10, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]
NEG_TO_BIN = {v: i for i, v in enumerate(NEG_BINS)}


def neg_a_to_bin_idx(neg_a: int) -> int:
    """neg_a 값을 가장 가까운 bin index로 변환."""
    if neg_a in NEG_TO_BIN:
        return NEG_TO_BIN[neg_a]
    # 가장 가까운 bin
    diffs = [abs(neg_a - b) for b in NEG_BINS]
    return diffs.index(min(diffs))


def bin_idx_to_neg_a(idx: int) -> int:
    """bin index를 neg_a 값으로 변환."""
    return NEG_BINS[idx]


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
    """feature_id 기준 stratified split."""
    rng = np.random.RandomState(seed)
    by_feat: Dict[int, List[Dict]] = defaultdict(list)
    for item in items:
        by_feat[item["feature_id"]].append(item)

    train_items, val_items = [], []
    for fid, group in by_feat.items():
        rng.shuffle(group)
        n_val = max(1, int(len(group) * val_ratio))
        val_items.extend(group[:n_val])
        train_items.extend(group[n_val:])
    return train_items, val_items


def evaluate(
    model: SlowFastHierarchicalClassifier,
    dataloader: DataLoader,
    h_index: Dict,
    device: torch.device,
) -> Dict:
    """Phase 20 평가: neg_a 14-class + 기존 3단 lookup 비교."""
    model.eval()
    leaf_to_neg = h_index["leaf_to_negligence"]

    # 직접 분류 결과
    neg_correct = 0
    neg_errors: List[float] = []
    # 3단 lookup 결과 (비교용)
    lookup_errors: List[float] = []
    # 앙상블
    ensemble_errors: List[float] = []

    feat_correct = 0
    total = 0

    with torch.no_grad():
        for batch in dataloader:
            slow_f, fast_f, grp_ids, feat_ids, a_ids, b_ids, neg_a, neg_b = batch
            slow_f = slow_f.to(device)
            fast_f = fast_f.to(device)
            grp_ids = grp_ids.to(device)

            out = model(slow_f, fast_f, grp_ids, conditioning_mode="soft")

            # ── Phase 20: neg_a 직접 분류 ──
            logits_neg = out["logits_neg"]  # (B, 14)
            pred_bin_idx = logits_neg.argmax(dim=1).cpu()

            for i in range(neg_a.size(0)):
                gt_na = neg_a[i].item()
                # 직접 분류
                pred_na = bin_idx_to_neg_a(pred_bin_idx[i].item())
                neg_errors.append(abs(pred_na - gt_na))
                gt_bin = neg_a_to_bin_idx(gt_na)
                if pred_bin_idx[i].item() == gt_bin:
                    neg_correct += 1

                # 3단 lookup
                fid = out["logits_feature"][i].argmax().item()
                aid = out["logits_a"][i].argmax().item()
                bid = out["logits_b"][i].argmax().item()
                lookup_neg = leaf_to_neg.get((fid, aid, bid))
                if lookup_neg is not None:
                    lookup_na = lookup_neg[0]
                else:
                    lookup_na = 50
                lookup_errors.append(abs(lookup_na - gt_na))

                # 앙상블 (단순 평균)
                ens_na = 0.5 * pred_na + 0.5 * lookup_na
                ensemble_errors.append(abs(ens_na - gt_na))

            # feature accuracy
            pred_feat = out["logits_feature"].argmax(dim=1).cpu()
            feat_correct += (pred_feat == feat_ids).sum().item()
            total += neg_a.size(0)

    mae_direct = np.mean(neg_errors) if neg_errors else 0.0
    mae_lookup = np.mean(lookup_errors) if lookup_errors else 0.0
    mae_ensemble = np.mean(ensemble_errors) if ensemble_errors else 0.0
    neg_acc = neg_correct / total if total > 0 else 0.0
    feat_acc = feat_correct / total if total > 0 else 0.0

    within_5 = np.mean([e <= 5 for e in neg_errors]) if neg_errors else 0.0
    within_10 = np.mean([e <= 10 for e in neg_errors]) if neg_errors else 0.0

    return {
        "mae_direct": round(mae_direct, 2),
        "mae_lookup": round(mae_lookup, 2),
        "mae_ensemble": round(mae_ensemble, 2),
        "neg_acc": round(neg_acc, 4),
        "feat_acc": round(feat_acc, 4),
        "within_5": round(within_5, 4),
        "within_10": round(within_10, 4),
        "total": total,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 20 neg_a 직접 분류 학습")
    parser.add_argument("--split", type=str, default="Training")
    parser.add_argument(
        "--data_root", type=str,
        default="/data/cyclamen/repos/blackbox-analysis/data/"
                "095.교통사고_영상_데이터/01.데이터",
    )
    parser.add_argument("--mapping_path", type=str, default="configs/mapping.json")
    parser.add_argument("--hierarchy_path", type=str, default="configs/hierarchy.json")
    parser.add_argument(
        "--resume", type=str,
        default="/data/cyclamen/repos/202609/outputs/checkpoints/phase14_car/best_mae.pt",
    )
    parser.add_argument(
        "--checkpoint_dir", type=str,
        default="/data/cyclamen/repos/202609/outputs/checkpoints/phase20",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="/data/cyclamen/repos/202609/outputs/phase20",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--object_id", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # 매핑/계층 로드
    with open(args.mapping_path, encoding="utf-8") as f:
        mapping = json.load(f)
    with open(args.hierarchy_path, encoding="utf-8") as f:
        hierarchy = json.load(f)
    h_index = build_hierarchy_index(hierarchy, mapping)

    # 데이터 로드
    logger.info(f"데이터 로드: {args.split}")
    samples = load_dataset(args.data_root, split=args.split, cache=True)
    items = filter_valid_samples_v2(samples, h_index, object_id=args.object_id)
    logger.info(f"유효 샘플: {len(items)}")

    train_items, val_items = _stratified_split(items, val_ratio=0.2, seed=args.seed)
    logger.info(f"Train: {len(train_items)}, Val: {len(val_items)}")

    # neg_a bin 분포 확인
    bin_counts = Counter(neg_a_to_bin_idx(item["negligence_a"]) for item in train_items)
    logger.info(f"Train neg_a bin 분포: {dict(sorted(bin_counts.items()))}")

    train_ds = VideoHierarchicalDataset(
        train_items, t_slow=8, t_fast=32,
        slow_size=224, fast_size=96, late_bias=0.7, augment=True,
    )
    val_ds = VideoHierarchicalDataset(
        val_items, t_slow=8, t_fast=32,
        slow_size=224, fast_size=96, late_bias=0.7, augment=False,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # 모델 초기화
    logger.info("모델 초기화")
    model = SlowFastHierarchicalClassifier(
        num_groups=h_index["num_groups"],
        num_features=h_index["num_features"],
        num_a_progress=h_index["num_a_progress"],
        num_b_progress=h_index["num_b_progress"],
        feature_to_a=h_index["feature_to_a"],
        feature_to_b=h_index["feature_to_b"],
        group_to_features=h_index["group_to_features"],
        group_embed_dim=32,
        feature_embed_dim=64,
        dropout=0.3,
        leaf_to_negligence=h_index["leaf_to_negligence"],
    ).to(device)

    # Phase14 checkpoint warm-start
    logger.info(f"Warm-start: {args.resume}")
    ckpt = torch.load(args.resume, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    if missing:
        logger.info(f"  Missing keys (새 head): {missing}")
    if unexpected:
        logger.warning(f"  Unexpected keys: {unexpected}")
    logger.info(f"  ✓ 가중치 로드 (saved epoch={ckpt.get('epoch', '?')})")

    # 전체 freeze, head_neg만 학습
    for param in model.parameters():
        param.requires_grad = False
    for param in model.head_neg.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"파라미터: 전체 {total_params:,} | 학습 가능 {trainable:,} (head_neg만)")

    # Class weight (불균형 보정)
    total_train = len(train_items)
    class_weights = torch.zeros(len(NEG_BINS), device=device)
    for bin_idx, count in bin_counts.items():
        class_weights[bin_idx] = total_train / (len(NEG_BINS) * max(count, 1))
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(
        model.head_neg.parameters(), lr=args.lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5, min_lr=1e-6,
    )

    # 학습 루프
    best_mae = float("inf")
    history: List[Dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        # head_neg 이외는 eval mode 유지 (dropout 등)
        model.slow_pathway.eval()
        model.fast_pathway.eval()
        model.head_a.eval()
        model.head_b.eval()
        model.head_c.eval()

        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0

        for batch in train_loader:
            slow_f, fast_f, grp_ids, feat_ids, a_ids, b_ids, neg_a, neg_b = batch
            slow_f = slow_f.to(device)
            fast_f = fast_f.to(device)
            grp_ids = grp_ids.to(device)

            # bin labels
            bin_labels = torch.tensor(
                [neg_a_to_bin_idx(na.item()) for na in neg_a],
                dtype=torch.long, device=device,
            )

            with torch.no_grad():
                # backbone + 기존 head는 grad 불필요
                visual = model.encode_visual(slow_f, fast_f)
                g_emb = model.group_embed(grp_ids)

            # head_neg만 grad 계산
            head_in = torch.cat([visual, g_emb], dim=1)
            logits_neg = model.head_neg(head_in)

            loss = criterion(logits_neg, bin_labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * neg_a.size(0)
            pred = logits_neg.argmax(dim=1)
            epoch_correct += (pred == bin_labels).sum().item()
            epoch_total += neg_a.size(0)

        train_loss = epoch_loss / epoch_total
        train_acc = epoch_correct / epoch_total

        # 평가
        val_metrics = evaluate(model, val_loader, h_index, device)
        mae = val_metrics["mae_direct"]

        scheduler.step(mae)
        current_lr = optimizer.param_groups[0]["lr"]

        logger.info(
            f"Ep{epoch:02d} | loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"MAE_direct={mae:.2f} MAE_lookup={val_metrics['mae_lookup']:.2f} "
            f"MAE_ens={val_metrics['mae_ensemble']:.2f} | "
            f"neg_acc={val_metrics['neg_acc']:.4f} w10={val_metrics['within_10']:.4f} | "
            f"lr={current_lr:.1e}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            **val_metrics,
        })

        if mae < best_mae:
            best_mae = mae
            ckpt_path = Path(args.checkpoint_dir) / "best_mae.pt"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_metrics": val_metrics,
            }, ckpt_path)
            logger.info(f"  ★ Best MAE={mae:.2f} saved → {ckpt_path}")

    # 최종 결과 저장
    summary = {
        "best_mae_direct": best_mae,
        "final_metrics": history[-1] if history else {},
        "history": history,
    }
    summary_path = Path(args.output_dir) / "phase20_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"요약 저장: {summary_path}")


if __name__ == "__main__":
    main()
