"""Phase 10 eval 전용 스크립트.

저장된 체크포인트를 로드해 지정 split 전체에 대해 평가를 수행한다.
학습 중 val 20%가 아닌 전체 split으로 최종 성능을 확인하기 위해 사용.

사용법:
    python src/phase10_eval.py \
        --ckpt outputs/checkpoints/phase10_car/phase10_best.pt \
        --split Validation
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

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
from src.phase25_train import VideoTrajDataset
from torch.utils.data import DataLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DATASET_ROOT = (
    "/data/cyclamen/repos/blackbox-analysis/data/"
    "095.교통사고_영상_데이터/01.데이터"
)
MAPPING_PATH = "configs/mapping.json"
HIERARCHY_PATH = "configs/hierarchy.json"
EVAL_OUT = "/data/cyclamen/repos/202609/outputs/phase10_eval_validation.json"


def evaluate_full(model, loader, device, hierarchy_index, use_traj=False):
    """전체 split eval — phase10_train.py의 evaluate()와 동일 로직."""
    model.eval()
    leaf_to_neg = hierarchy_index["leaf_to_negligence"]

    mae_list = []
    feat_correct = a_correct = b_correct = 0
    within_10 = within_20 = 0
    total = 0
    feat_topk = {1: 0, 3: 0, 5: 0}
    neg_coverage_10 = 0

    with torch.no_grad():
        for batch in loader:
            if use_traj:
                (slow_f, fast_f, grp_ids, feat_ids, a_ids, b_ids,
                 neg_a, neg_b, traj_seq) = batch
            else:
                (slow_f, fast_f, grp_ids, feat_ids, a_ids, b_ids,
                 neg_a, neg_b) = batch
                traj_seq = None

            slow_f = slow_f.to(device)
            fast_f = fast_f.to(device)
            grp_ids = grp_ids.to(device)
            traj_kw = {}
            if traj_seq is not None:
                traj_kw["traj_seq"] = traj_seq.to(device)

            out = model(slow_f, fast_f, grp_ids, **traj_kw)

            logits_feat = out["logits_feature"]
            logits_a = out["logits_a"]
            logits_b = out["logits_b"]

            feat_pred = logits_feat.argmax(dim=1).cpu()
            a_pred = logits_a.argmax(dim=1).cpu()
            b_pred = logits_b.argmax(dim=1).cpu()

            B = slow_f.size(0)

            for k in feat_topk:
                topk_preds = logits_feat.cpu().topk(
                    min(k, logits_feat.size(1)), dim=1
                ).indices
                match = (topk_preds == feat_ids.unsqueeze(1)).any(dim=1)
                feat_topk[k] += match.sum().item()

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="Validation", choices=["Training", "Validation"])
    parser.add_argument("--object_id", type=int, default=0)
    parser.add_argument("--pov", type=int, default=None,
                        help="시점 필터: 1=1인칭(기본), 3=3인칭. None이면 기본값(1)")
    parser.add_argument("--eval_out", type=str, default=None,
                        help="결과 JSON 저장 경로 (기본: EVAL_OUT)")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pov_str = f"pov={args.pov}" if args.pov else "pov=default(1)"
    logger.info(f"Device: {device} | Checkpoint: {args.ckpt} | Split: {args.split} | {pov_str}")

    # 매핑/계층 로드
    with open(MAPPING_PATH, encoding="utf-8") as f:
        mapping = json.load(f)
    with open(HIERARCHY_PATH, encoding="utf-8") as f:
        hierarchy = json.load(f)
    h_index = build_hierarchy_index(hierarchy, mapping)
    logger.info(
        f"그룹: {h_index['num_groups']} | feature: {h_index['num_features']} | "
        f"a: {h_index['num_a_progress']} | b: {h_index['num_b_progress']}"
    )

    # 데이터셋
    logger.info(f"[데이터] {args.split} split 로드 중...")
    samples = load_dataset(DATASET_ROOT, split=args.split, cache=True)
    items = filter_valid_samples_v2(samples, h_index, object_id=args.object_id,
                                    pov=args.pov)
    logger.info(f"  유효 샘플: {len(items)}")

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {})
    traj_seq_dim = cfg.get("traj_seq_dim", 0)

    # Phase 25 trajectory encoder 사용 시 VideoTrajDataset
    use_traj = traj_seq_dim > 0
    if use_traj:
        ds = VideoTrajDataset(
            items,
            t_slow=cfg.get("t_slow", 8),
            t_fast=cfg.get("t_fast", 32),
            slow_size=cfg.get("slow_size", 224),
            fast_size=cfg.get("fast_size", 96),
            late_bias=0.7,
            augment=False,
        )
    else:
        ds = VideoHierarchicalDataset(
            items,
            t_slow=cfg.get("t_slow", 8),
            t_fast=cfg.get("t_fast", 32),
            slow_size=cfg.get("slow_size", 224),
            fast_size=cfg.get("fast_size", 96),
            late_bias=0.7,
            augment=False,
        )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # 모델 로드 (Phase 25 trajectory encoder 지원)
    model = SlowFastHierarchicalClassifier(
        num_groups=h_index["num_groups"],
        num_features=h_index["num_features"],
        num_a_progress=h_index["num_a_progress"],
        num_b_progress=h_index["num_b_progress"],
        feature_to_a=h_index["feature_to_a"],
        feature_to_b=h_index["feature_to_b"],
        group_to_features=h_index["group_to_features"],
        group_embed_dim=cfg.get("group_embed_dim", 32),
        feature_embed_dim=cfg.get("feature_embed_dim", 64),
        dropout=cfg.get("dropout", 0.3),
        leaf_to_negligence=h_index["leaf_to_negligence"],
        traj_seq_dim=traj_seq_dim,
    ).to(device)
    model.load_state_dict(ckpt["model_state"], strict=False)
    logger.info(f"  체크포인트 로드 완료 (저장 epoch: {ckpt.get('epoch', '?')})")

    # 평가
    logger.info("[평가 시작]")
    metrics = evaluate_full(model, loader, device, h_index, use_traj=use_traj)
    metrics["ckpt_epoch"] = ckpt.get("epoch", -1)
    metrics["split"] = args.split
    metrics["pov"] = args.pov
    metrics["phase8_neg_coverage_10"] = 0.742
    metrics["phase8_feat_top3"] = 0.75

    print("\n" + "=" * 70)
    print(f"=== Phase 10 Eval ({args.split}, {pov_str}) — Epoch {metrics['ckpt_epoch']} ===")
    print(f"  MAE:                  {metrics['mae']:.4f}  (random=27.0)")
    print(f"  Feature Acc (top-1):  {metrics['feature_acc']:.4f}")
    print(f"  Feature Top-3 Recall: {metrics['feat_top3_recall']:.4f}  (Phase 8 ~0.75)")
    print(f"  Feature Top-5 Recall: {metrics['feat_top5_recall']:.4f}")
    print(f"  Neg ±10 Coverage:     {metrics['neg_coverage_10_top3']:.4f}  (Phase 8=0.742)")
    print(f"  ±10 이내:             {metrics['within_10']:.4f}")
    print(f"  ±20 이내:             {metrics['within_20']:.4f}")
    print(f"  샘플 수:              {metrics['n_samples']}")
    print("=" * 70)

    out_path = args.eval_out or EVAL_OUT
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.info(f"✓ 결과 저장: {out_path}")


if __name__ == "__main__":
    main()
