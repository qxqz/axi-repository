"""Phase 19: SlowFast Feature Head + Hierarchy Lookup 하이브리드 평가.

Phase14 SlowFast의 feature head(feat_top3=0.90)만 사용하고,
a/b progress head는 건너뛰어 hierarchy lookup으로 과실비율을 바로 반환한다.

Oracle 평가에서 GT feature → MAE≈0.27 확인됨.
feat_top3=0.90이면 이론적으로 MAE 10 이하 기대.
"""

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 19 Hybrid 평가")
    parser.add_argument("--split", type=str, default="Validation")
    parser.add_argument(
        "--data_root", type=str,
        default="/data/cyclamen/repos/blackbox-analysis/data/"
                "095.교통사고_영상_데이터/01.데이터",
    )
    parser.add_argument("--mapping_path", type=str, default="configs/mapping.json")
    parser.add_argument("--hierarchy_path", type=str, default="configs/hierarchy.json")
    parser.add_argument(
        "--checkpoint", type=str,
        default="/data/cyclamen/repos/202609/outputs/checkpoints/phase14_car/best_mae.pt",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="/data/cyclamen/repos/202609/outputs/phase19_hybrid",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--object_id", type=int, default=0, help="0=차대차")
    return parser.parse_args()


# ── Feature → 과실비율 테이블 ─────────────────────────────────────────

def build_feature_negligence_table(
    hierarchy: Dict,
    mapping: Dict,
) -> Dict[Tuple[int, int], Tuple[float, float]]:
    """(group_id, feature_id) → (mean_neg_a, mean_neg_b) 매핑 생성.

    hierarchy의 각 (place, feature) 조합 내 모든 leaf의 과실비율 평균을 계산.
    """
    object_to_id = {v: int(k) for k, v in mapping["object"].items()}
    place_to_id = {v: int(k) for k, v in mapping["place"].items()}
    feature_to_id = {v: int(k) for k, v in mapping["feature"].items()}

    # build_hierarchy_index와 동일한 group_id 매핑 재사용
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
    raw_to_gid = {raw: idx for idx, raw in enumerate(group_ids_sorted)}

    # (group_id, feature_id) → [neg_a, ...] 수집
    neg_collect: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)

    for obj_name, places in hierarchy.items():
        obj_id = object_to_id.get(obj_name, -1)
        if obj_id < 0:
            continue
        for place_name, features in places.items():
            place_id = place_to_id.get(place_name, -1)
            if place_id < 0:
                continue
            raw_gid = obj_id * 15 + place_id
            gid = raw_to_gid[raw_gid]

            for feat_name, types in features.items():
                feat_id = feature_to_id.get(feat_name, -1)
                if feat_id < 0:
                    continue
                for key, leaf in types.items():
                    if isinstance(leaf, dict) and "negligence_A" in leaf:
                        neg_collect[(gid, feat_id)].append(
                            (int(leaf["negligence_A"]), int(leaf["negligence_B"]))
                        )

    # 평균 계산
    table: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for key, neg_list in neg_collect.items():
        mean_a = np.mean([n[0] for n in neg_list])
        mean_b = np.mean([n[1] for n in neg_list])
        table[key] = (round(mean_a, 2), round(mean_b, 2))

    logger.info(f"Feature-Negligence 테이블: {len(table)}개 (group, feature) 조합")
    return table


# ── 전략별 과실비율 예측 ──────────────────────────────────────────────

def predict_by_strategy(
    logits_feat: torch.Tensor,
    grp_ids: torch.Tensor,
    feat_neg_table: Dict[Tuple[int, int], Tuple[float, float]],
    strategy: str,
    k: int = 3,
    fallback_neg: float = 50.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Feature logits에서 전략별 과실비율 예측.

    Args:
        logits_feat: (B, num_features) feature logits.
        grp_ids: (B,) group IDs.
        feat_neg_table: (group_id, feature_id) → (mean_neg_a, mean_neg_b).
        strategy: "top1", "top3_weighted", "top5_weighted".
        k: top-K 개수.
        fallback_neg: 테이블에 없을 때 기본값.

    Returns:
        (pred_neg_a, pred_neg_b) 각각 (B,) 배열.
    """
    B = logits_feat.size(0)
    probs = F.softmax(logits_feat, dim=1)  # (B, num_features)
    pred_a = np.zeros(B)
    pred_b = np.zeros(B)

    for i in range(B):
        gid = grp_ids[i].item()

        if strategy == "top1":
            feat_id = probs[i].argmax().item()
            neg = feat_neg_table.get((gid, feat_id), (fallback_neg, fallback_neg))
            pred_a[i] = neg[0]
            pred_b[i] = neg[1]
        else:
            # top-K weighted
            topk_vals, topk_ids = probs[i].topk(k)
            topk_probs = topk_vals / topk_vals.sum()  # 재정규화

            wa, wb = 0.0, 0.0
            for j in range(k):
                fid = topk_ids[j].item()
                p = topk_probs[j].item()
                neg = feat_neg_table.get((gid, fid), (fallback_neg, fallback_neg))
                wa += p * neg[0]
                wb += p * neg[1]
            pred_a[i] = wa
            pred_b[i] = wb

    return pred_a, pred_b


# ── 메인 ──────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # 매핑/계층 로드
    with open(args.mapping_path, encoding="utf-8") as f:
        mapping = json.load(f)
    with open(args.hierarchy_path, encoding="utf-8") as f:
        hierarchy = json.load(f)

    h_index = build_hierarchy_index(hierarchy, mapping)
    feat_neg_table = build_feature_negligence_table(hierarchy, mapping)

    place_map = {int(k): v for k, v in mapping["place"].items()}
    feature_map = {int(k): v for k, v in mapping["feature"].items()}

    # 데이터 로드
    logger.info(f"데이터 로드: {args.split}")
    samples = load_dataset(args.data_root, split=args.split, cache=True)
    items = filter_valid_samples_v2(samples, h_index, object_id=args.object_id)
    logger.info(f"유효 샘플: {len(items)}")

    val_ds = VideoHierarchicalDataset(
        items,
        t_slow=8, t_fast=32,
        slow_size=224, fast_size=96,
        late_bias=0.7, augment=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=True,
    )

    # 모델 로드
    logger.info(f"체크포인트 로드: {args.checkpoint}")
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

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    logger.info("모델 로드 완료")

    # 평가 루프
    strategies = ["top1", "top3_weighted", "top5_weighted"]
    strategy_k = {"top1": 1, "top3_weighted": 3, "top5_weighted": 5}

    all_gt_a: List[float] = []
    all_gt_b: List[float] = []
    all_preds: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {s: [] for s in strategies}
    all_feat_ids: List[int] = []
    all_grp_ids: List[int] = []
    feat_correct = 0
    feat_top3_hit = 0
    total = 0

    start_time = time.time()

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            # Dataset은 tuple 반환: (slow, fast, grp, feat, a, b, neg_a, neg_b)
            slow_frames, fast_frames, grp_ids, feat_ids, _, _, neg_a, neg_b = batch
            slow_frames = slow_frames.to(device)
            fast_frames = fast_frames.to(device)
            grp_ids = grp_ids.to(device)

            # forward — feature logits만 사용
            out = model(
                slow_frames, fast_frames, grp_ids,
                conditioning_mode="soft",
            )
            logits_feat = out["logits_feature"]

            # feature accuracy
            pred_feat = logits_feat.argmax(dim=1).cpu()
            feat_correct += (pred_feat == feat_ids).sum().item()

            # top-3 recall
            top3_ids = logits_feat.topk(3, dim=1).indices.cpu()
            for i in range(feat_ids.size(0)):
                if feat_ids[i].item() in top3_ids[i].tolist():
                    feat_top3_hit += 1

            total += feat_ids.size(0)

            # 전략별 예측
            for s in strategies:
                pa, pb = predict_by_strategy(
                    logits_feat, grp_ids, feat_neg_table,
                    strategy=s, k=strategy_k[s],
                )
                all_preds[s].append((pa, pb))

            all_gt_a.extend(neg_a.numpy().tolist())
            all_gt_b.extend(neg_b.numpy().tolist())
            all_feat_ids.extend(feat_ids.numpy().tolist())
            all_grp_ids.extend(grp_ids.cpu().numpy().tolist())

            if (batch_idx + 1) % 100 == 0:
                elapsed = time.time() - start_time
                logger.info(
                    f"  [{batch_idx+1}/{len(val_loader)}] "
                    f"feat_acc={feat_correct/total:.4f} "
                    f"elapsed={elapsed:.0f}s"
                )

    elapsed_total = time.time() - start_time
    gt_a = np.array(all_gt_a)
    gt_b = np.array(all_gt_b)

    feat_acc = feat_correct / total
    feat_top3_recall = feat_top3_hit / total

    logger.info("=" * 60)
    logger.info("Phase 19 Hybrid 평가 결과")
    logger.info("=" * 60)
    logger.info(f"총 샘플: {total}, 처리시간: {elapsed_total:.0f}s")
    logger.info(f"feat_top1_acc: {feat_acc:.4f}")
    logger.info(f"feat_top3_recall: {feat_top3_recall:.4f}")
    logger.info("")

    results: Dict = {
        "total": total,
        "elapsed_seconds": round(elapsed_total, 1),
        "feat_top1_acc": round(feat_acc, 4),
        "feat_top3_recall": round(feat_top3_recall, 4),
        "strategies": {},
    }

    for s in strategies:
        preds_a = np.concatenate([p[0] for p in all_preds[s]])
        preds_b = np.concatenate([p[1] for p in all_preds[s]])

        mae_a = np.mean(np.abs(preds_a - gt_a))
        mae_b = np.mean(np.abs(preds_b - gt_b))
        within_5 = np.mean(np.abs(preds_a - gt_a) <= 5)
        within_10 = np.mean(np.abs(preds_a - gt_a) <= 10)
        within_20 = np.mean(np.abs(preds_a - gt_a) <= 20)

        logger.info(f"[{s}] MAE_A={mae_a:.2f} MAE_B={mae_b:.2f} "
                     f"within5={within_5:.4f} within10={within_10:.4f} within20={within_20:.4f}")

        results["strategies"][s] = {
            "mae_a": round(mae_a, 2),
            "mae_b": round(mae_b, 2),
            "within_5": round(within_5, 4),
            "within_10": round(within_10, 4),
            "within_20": round(within_20, 4),
        }

    # place별 MAE (top1 기준)
    logger.info("")
    logger.info("--- Place별 MAE (top1) ---")
    preds_top1_a = np.concatenate([p[0] for p in all_preds["top1"]])

    # group_id → place_id 역매핑
    existing_groups = sorted(set(all_grp_ids))

    place_errors: Dict[str, List[float]] = defaultdict(list)
    feature_errors: Dict[str, List[float]] = defaultdict(list)
    for i in range(total):
        err = abs(preds_top1_a[i] - gt_a[i])
        # group_id로부터 place 추정은 복잡 → feature별만 기록
        fid = all_feat_ids[i]
        fname = feature_map.get(fid, f"feat_{fid}")
        feature_errors[fname].append(err)

    logger.info("--- Feature별 MAE (top1, 상위 15개) ---")
    sorted_feats = sorted(feature_errors.items(), key=lambda x: -len(x[1]))[:15]
    feat_mae_dict = {}
    for fname, errs in sorted_feats:
        m = np.mean(errs)
        logger.info(f"  {fname}: MAE={m:.2f} (n={len(errs)})")
        feat_mae_dict[fname] = round(m, 2)

    results["feature_mae_top1"] = feat_mae_dict

    # 저장
    summary_path = output_dir / "phase19_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"\n요약 저장: {summary_path}")


if __name__ == "__main__":
    main()
