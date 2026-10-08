"""Phase 20 Ablation: val split 차이 vs head_neg 효과 분리 검증.

3가지 모드:
  fair_p14_on_p20split: Phase14 ckpt + Phase20 split → split 영향 확인
  fair_p20_on_p14split: Phase20 ckpt + Phase14 split → head_neg 효과 확인
  random_head_neg:      Phase14 ckpt (head_neg random) + Phase20 split → baseline
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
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

# neg_a 14개 유니크 값 → bin index (Phase 20과 동일)
NEG_BINS = [0, 10, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]
NEG_TO_BIN = {v: i for i, v in enumerate(NEG_BINS)}


def neg_a_to_bin_idx(neg_a: int) -> int:
    if neg_a in NEG_TO_BIN:
        return NEG_TO_BIN[neg_a]
    diffs = [abs(neg_a - b) for b in NEG_BINS]
    return diffs.index(min(diffs))


def bin_idx_to_neg_a(idx: int) -> int:
    return NEG_BINS[idx]


# ── 두 가지 split 함수 ──────────────────────────────────────────────────────


def _stratified_split_group(
    items: List[Dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """Phase 14 방식: group_id 기준 stratified split."""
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


def _stratified_split_feature(
    items: List[Dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """Phase 20 방식: feature_id 기준 stratified split."""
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


# ── 통합 evaluate ────────────────────────────────────────────────────────────


def evaluate_all(
    model: SlowFastHierarchicalClassifier,
    dataloader: DataLoader,
    h_index: Dict,
    device: torch.device,
    has_head_neg: bool = True,
) -> Dict:
    """3단 lookup + direct(14-class) 동시 평가."""
    model.eval()
    leaf_to_neg = h_index["leaf_to_negligence"]

    lookup_errors: List[float] = []
    direct_errors: List[float] = []
    ensemble_errors: List[float] = []

    feat_correct = a_correct = b_correct = 0
    neg_correct = 0
    total = 0

    with torch.no_grad():
        for batch in dataloader:
            slow_f, fast_f, grp_ids, feat_ids, a_ids, b_ids, neg_a, neg_b = batch
            slow_f = slow_f.to(device)
            fast_f = fast_f.to(device)
            grp_ids = grp_ids.to(device)

            out = model(slow_f, fast_f, grp_ids, conditioning_mode="soft")

            feat_pred = out["logits_feature"].argmax(dim=1).cpu()
            a_pred = out["logits_a"].argmax(dim=1).cpu()
            b_pred = out["logits_b"].argmax(dim=1).cpu()

            # head_neg 출력
            logits_neg = out.get("logits_neg")
            if logits_neg is not None and has_head_neg:
                pred_bin_idx = logits_neg.argmax(dim=1).cpu()

            B = slow_f.size(0)
            for i in range(B):
                gt_na = neg_a[i].item()

                # 3단 lookup
                fp = feat_pred[i].item()
                ap = a_pred[i].item()
                bp = b_pred[i].item()
                neg = leaf_to_neg.get((fp, ap, bp))
                lookup_na = neg[0] if neg else 50
                lookup_errors.append(abs(lookup_na - gt_na))

                # direct 14-class
                if logits_neg is not None and has_head_neg:
                    pred_na = bin_idx_to_neg_a(pred_bin_idx[i].item())
                    direct_errors.append(abs(pred_na - gt_na))
                    gt_bin = neg_a_to_bin_idx(gt_na)
                    if pred_bin_idx[i].item() == gt_bin:
                        neg_correct += 1
                    # 앙상블
                    ens_na = 0.5 * pred_na + 0.5 * lookup_na
                    ensemble_errors.append(abs(ens_na - gt_na))

                # accuracy
                if fp == feat_ids[i].item():
                    feat_correct += 1
                if ap == a_ids[i].item():
                    a_correct += 1
                if bp == b_ids[i].item():
                    b_correct += 1

            total += B

    result = {
        "mae_lookup": round(float(np.mean(lookup_errors)), 2),
        "feat_acc": round(feat_correct / total, 4),
        "a_acc": round(a_correct / total, 4),
        "b_acc": round(b_correct / total, 4),
        "total": total,
    }

    if direct_errors:
        within_5 = np.mean([e <= 5 for e in direct_errors])
        within_10 = np.mean([e <= 10 for e in direct_errors])
        result.update({
            "mae_direct": round(float(np.mean(direct_errors)), 2),
            "mae_ensemble": round(float(np.mean(ensemble_errors)), 2),
            "neg_acc": round(neg_correct / total, 4),
            "within_5": round(float(within_5), 4),
            "within_10": round(float(within_10), 4),
        })

    # lookup within_10/20
    lookup_w10 = np.mean([e <= 10 for e in lookup_errors])
    lookup_w20 = np.mean([e <= 20 for e in lookup_errors])
    result["lookup_within_10"] = round(float(lookup_w10), 4)
    result["lookup_within_20"] = round(float(lookup_w20), 4)

    return result


# ── 모델 로드 ────────────────────────────────────────────────────────────────


def load_model(
    ckpt_path: str,
    h_index: Dict,
    device: torch.device,
) -> SlowFastHierarchicalClassifier:
    """체크포인트에서 모델 로드. head_neg 없는 ckpt도 허용."""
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

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(
        ckpt["model_state"], strict=False,
    )
    if missing:
        logger.info(f"  Missing keys: {missing}")
    if unexpected:
        logger.warning(f"  Unexpected keys: {unexpected}")
    logger.info(
        f"  ✓ 가중치 로드 완료 (epoch={ckpt.get('epoch', '?')})"
    )
    return model


# ── Main ─────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 20 Ablation")
    parser.add_argument(
        "--mode", type=str, required=True,
        choices=[
            "fair_p14_on_p20split",
            "fair_p20_on_p14split",
            "random_head_neg",
        ],
    )
    parser.add_argument("--split", type=str, default="Training")
    parser.add_argument(
        "--data_root", type=str,
        default="/data/cyclamen/repos/blackbox-analysis/data/"
                "095.교통사고_영상_데이터/01.데이터",
    )
    parser.add_argument("--mapping_path", type=str, default="configs/mapping.json")
    parser.add_argument("--hierarchy_path", type=str, default="configs/hierarchy.json")
    parser.add_argument(
        "--ckpt_p14", type=str,
        default="/data/cyclamen/repos/202609/outputs/checkpoints/phase14_car/best_mae.pt",
    )
    parser.add_argument(
        "--ckpt_p20", type=str,
        default="/data/cyclamen/repos/202609/outputs/checkpoints/phase20/best_mae.pt",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="/data/cyclamen/repos/202609/outputs/phase20",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--object_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Mode: {args.mode} | Device: {device}")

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

    # 모드별 실행
    if args.mode == "fair_p14_on_p20split":
        # Phase 14 checkpoint + Phase 20의 feature_id split
        _, val_items = _stratified_split_feature(items, seed=args.seed)
        logger.info(f"Split: feature_id 기준 | Val: {len(val_items)}")

        model = load_model(args.ckpt_p14, h_index, device)
        # head_neg는 random init (Phase14 ckpt에 없으므로)
        has_head_neg = False

    elif args.mode == "fair_p20_on_p14split":
        # Phase 20 checkpoint + Phase 14의 group_id split
        _, val_items = _stratified_split_group(items, seed=args.seed)
        logger.info(f"Split: group_id 기준 | Val: {len(val_items)}")

        model = load_model(args.ckpt_p20, h_index, device)
        has_head_neg = True

    elif args.mode == "random_head_neg":
        # Phase 14 checkpoint + Phase 20 split + random head_neg
        _, val_items = _stratified_split_feature(items, seed=args.seed)
        logger.info(f"Split: feature_id 기준 | Val: {len(val_items)}")

        model = load_model(args.ckpt_p14, h_index, device)
        # head_neg는 이미 random init 상태 (Phase14 ckpt에 없으므로)
        has_head_neg = True

    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    val_ds = VideoHierarchicalDataset(
        val_items, t_slow=8, t_fast=32,
        slow_size=224, fast_size=96, late_bias=0.7, augment=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # 평가
    logger.info("평가 시작...")
    metrics = evaluate_all(model, val_loader, h_index, device, has_head_neg)

    result = {
        "mode": args.mode,
        "checkpoint": "phase14" if "p14" in args.mode or args.mode == "random_head_neg" else "phase20",
        "split_method": "feature_id" if "p20split" in args.mode or args.mode == "random_head_neg" else "group_id",
        **metrics,
    }

    logger.info("=" * 60)
    logger.info(f"결과: {args.mode}")
    for k, v in result.items():
        logger.info(f"  {k}: {v}")
    logger.info("=" * 60)

    # 결과 저장 (기존 파일에 append)
    output_path = Path(args.output_dir) / "ablation_results.json"
    existing = []
    if output_path.exists():
        with open(output_path, encoding="utf-8") as f:
            existing = json.load(f)
    existing.append(result)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    logger.info(f"결과 저장: {output_path}")


if __name__ == "__main__":
    main()
