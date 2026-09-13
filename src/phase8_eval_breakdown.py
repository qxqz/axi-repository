"""Phase 8 체크포인트로부터 feature별 / spatial-temporal 분류별 MAE 분석.

목적:
    - 모델이 어떤 유형의 feature에서 잘 맞추고 못 맞추는지 파악
    - spatial(정적 장면) vs temporal(시간 흐름) 분류별 성능 비교
    - feature별 상세 MAE / acc 출력 → CSV 저장

실행:
    sbatch scripts/phase8_eval_breakdown.sh
"""

import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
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

# ── 설정 ─────────────────────────────────────────────────────────────────────

CONFIG = {
    "dataset_root": (
        "/data/cyclamen/repos/blackbox-analysis/data/"
        "095.교통사고_영상_데이터/01.데이터"
    ),
    "mapping_path": "configs/mapping.json",
    "hierarchy_path": "configs/hierarchy.json",
    "checkpoint_path": "/data/cyclamen/repos/202609/outputs/checkpoints/phase8/phase8_best.pt",
    "output_dir": "/data/cyclamen/repos/202609/outputs/eval_breakdown",
    # 사고 객체 필터 (None=전체, 0=차대차)
    "object_id": 0,
    # 모델 하이퍼파라미터 (학습 시와 동일)
    "t_slow": 8,
    "t_fast": 32,
    "slow_size": 224,
    "fast_size": 96,
    "group_embed_dim": 32,
    "feature_embed_dim": 64,
    "dropout": 0.3,
    "batch_size": 4,
    "num_workers": 4,
    "val_ratio": 0.2,
    "seed": 42,
}

# ── feature 태그 (spatial / temporal / mixed) ─────────────────────────────────
# spatial  : 단일 프레임으로 판단 가능 (도로 구조, 신호, 표지)
# temporal : 시간 흐름이 필요 (진입 순서, 추월 과정, 충돌 전후)
# mixed    : 정적 + 동적 요소 혼재

FEATURE_TAGS: Dict[str, str] = {
    "2개차량이나란히통행가능한차로폭": "spatial",
    "2개차로동시우회전": "temporal",
    "갓길진로변경": "temporal",
    "교차로내진로변경": "temporal",
    "교차로대로와소로": "spatial",
    "교차로동일폭도로": "spatial",
    "긴급자동차사고": "mixed",
    "낙하물": "spatial",
    "노면표시위반사고": "mixed",
    "단일로중앙선없음": "spatial",
    "대로와소로": "spatial",
    "동일폭도로": "spatial",
    "마주보는이륜차와자동차간의사고": "mixed",
    "마주보는자전거와자동차간의사고": "mixed",
    "보도와차도": "spatial",
    "보도와차도구분없음": "spatial",
    "보행자": "mixed",
    "보행자전용도로": "spatial",
    "비보호좌회전표지있음": "spatial",
    "상대차량이맞은편방향에서진입": "temporal",
    "상대차량이측면방향에서진입": "temporal",
    "선행차량과후행차량": "temporal",
    "신호등이한쪽차량방향에만있음": "spatial",
    "안전지대통과사고": "temporal",
    "역주행사고중앙선침범": "temporal",
    "열린문접촉사고": "mixed",
    "유턴구역": "spatial",
    "이면도로교행사고": "temporal",
    "인도에서차도가아닌장소로진입": "temporal",
    "일방통행표지가한쪽방향에만있음": "spatial",
    "일시정지표시가한쪽방향에만있음": "spatial",
    "일시정지표지가한쪽방향에만있음": "spatial",
    "자동차교차로통과전": "temporal",
    "자동차교차로통과후": "temporal",
    "자동차와이륜차가나란히통행가능한차로폭": "spatial",
    "자동차와자전거가나란히통행가능한차로폭": "spatial",
    "자동차횡단보도통과전": "temporal",
    "자동차횡단보도통과후": "temporal",
    "자전거우선도로": "spatial",
    "자전거전용도로": "spatial",
    "자전거전용차로": "spatial",
    "자전거횡단도로": "spatial",
    "정차후출발사고": "temporal",
    "정체도로": "temporal",
    "좌/우회전각도가90도미만": "spatial",
    "주정차": "mixed",
    "주차구역과통로": "spatial",
    "주행차로와주행차로": "spatial",
    "주행차로와추월차로": "spatial",
    "직선도로": "spatial",
    "차도가아닌장소": "spatial",
    "차도가아닌장소에서차도로진입": "temporal",
    "차도에서차도가아닌장소로진입": "temporal",
    "차로감소도로합류": "temporal",
    "차로변경진로변경": "temporal",
    "추돌": "temporal",
    "추돌사고": "temporal",
    "추월사고": "temporal",
    "합류": "temporal",
    "회전차로1차로형": "spatial",
    "회전차로2차로형": "spatial",
}


# ── 유틸리티 ─────────────────────────────────────────────────────────────────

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
    """group_id 기준 stratified train/val 분할."""
    rng = np.random.RandomState(seed)
    from collections import defaultdict as dd

    group_indices: Dict[int, List[int]] = dd(list)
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


# ── 평가 ─────────────────────────────────────────────────────────────────────

def evaluate_with_breakdown(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    hierarchy_index: Dict,
    feature_id_to_name: Dict[int, str],
) -> Dict:
    """feature별 / spatial-temporal별로 MAE와 정확도를 분류해서 반환.

    Returns:
        {
            "overall": {mae, feature_acc, a_acc, b_acc, within_10, within_20},
            "per_feature": {
                feature_name: {mae, feature_correct, a_correct, b_correct,
                               n, tag, gt_counts_by_tag}
            },
            "per_tag": {
                "spatial": {mae, feature_acc, a_acc, b_acc, n},
                "temporal": {...},
                "mixed": {...},
            },
            "feature_confusion": {feat_name: {pred_feat_name: count}},  # 오분류 top-k
        }
    """
    model.eval()
    leaf_to_neg = hierarchy_index["leaf_to_negligence"]

    # feature별 누적 버퍼
    feat_buf: Dict[str, Dict] = defaultdict(lambda: {
        "mae_list": [],
        "feat_correct": 0,
        "a_correct": 0,
        "b_correct": 0,
        "n": 0,
        "pred_feat_counts": defaultdict(int),  # 오분류 분석용
    })

    all_mae: List[float] = []
    all_within_10 = all_within_20 = 0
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
                gt_fid = feat_ids[i].item()
                gt_aid = a_ids[i].item()
                gt_bid = b_ids[i].item()
                gt_neg_a = neg_a[i].item()

                neg = leaf_to_neg.get((fp, ap, bp))
                pred_neg_a = neg[0] if neg else 50
                err = abs(pred_neg_a - gt_neg_a)

                all_mae.append(err)
                if err <= 10:
                    all_within_10 += 1
                if err <= 20:
                    all_within_20 += 1
                total += 1

                # GT feature 이름으로 버퍼에 기록
                gt_feat_name = feature_id_to_name.get(gt_fid, f"unknown_{gt_fid}")
                pred_feat_name = feature_id_to_name.get(fp, f"unknown_{fp}")

                buf = feat_buf[gt_feat_name]
                buf["mae_list"].append(err)
                buf["n"] += 1
                if fp == gt_fid:
                    buf["feat_correct"] += 1
                if ap == gt_aid:
                    buf["a_correct"] += 1
                if bp == gt_bid:
                    buf["b_correct"] += 1
                buf["pred_feat_counts"][pred_feat_name] += 1

    # ── feature별 집계 ─────────────────────────────────────────────────────────
    per_feature: Dict[str, Dict] = {}
    for feat_name, buf in feat_buf.items():
        n = buf["n"]
        if n == 0:
            continue
        tag = FEATURE_TAGS.get(feat_name, "unknown")
        mae_arr = buf["mae_list"]
        # 오분류 상위 5개
        wrong_preds = {
            k: v for k, v in buf["pred_feat_counts"].items()
            if k != feat_name
        }
        top_wrong = sorted(wrong_preds.items(), key=lambda x: -x[1])[:5]

        per_feature[feat_name] = {
            "tag": tag,
            "n": n,
            "mae": float(np.mean(mae_arr)),
            "mae_std": float(np.std(mae_arr)),
            "feature_acc": buf["feat_correct"] / n,
            "a_acc": buf["a_correct"] / n,
            "b_acc": buf["b_correct"] / n,
            "within_10": sum(1 for e in mae_arr if e <= 10) / n,
            "within_20": sum(1 for e in mae_arr if e <= 20) / n,
            "top_wrong_pred_features": top_wrong,
        }

    # ── tag별 집계 ────────────────────────────────────────────────────────────
    tag_buf: Dict[str, Dict] = defaultdict(lambda: {
        "mae_list": [], "feat_correct": 0, "a_correct": 0, "b_correct": 0, "n": 0
    })
    for feat_name, stats in per_feature.items():
        tag = stats["tag"]
        n = stats["n"]
        tag_buf[tag]["mae_list"].extend(feat_buf[feat_name]["mae_list"])
        tag_buf[tag]["feat_correct"] += int(stats["feature_acc"] * n)
        tag_buf[tag]["a_correct"] += int(stats["a_acc"] * n)
        tag_buf[tag]["b_correct"] += int(stats["b_acc"] * n)
        tag_buf[tag]["n"] += n

    per_tag: Dict[str, Dict] = {}
    for tag, buf in tag_buf.items():
        n = buf["n"]
        if n == 0:
            continue
        per_tag[tag] = {
            "n": n,
            "mae": float(np.mean(buf["mae_list"])),
            "feature_acc": buf["feat_correct"] / n,
            "a_acc": buf["a_correct"] / n,
            "b_acc": buf["b_correct"] / n,
            "within_10": sum(1 for e in buf["mae_list"] if e <= 10) / n,
            "within_20": sum(1 for e in buf["mae_list"] if e <= 20) / n,
        }

    overall = {
        "mae": float(np.mean(all_mae)) if all_mae else 0.0,
        "within_10": all_within_10 / total if total else 0.0,
        "within_20": all_within_20 / total if total else 0.0,
        "n_samples": total,
    }

    return {
        "overall": overall,
        "per_feature": per_feature,
        "per_tag": per_tag,
    }


def print_summary(results: Dict) -> None:
    """분석 결과 콘솔 출력."""
    print("\n" + "=" * 70)
    print("=== Overall ===")
    ov = results["overall"]
    print(f"  MAE: {ov['mae']:.2f}  (random baseline ≈ 27.0)")
    print(f"  ±10: {ov['within_10']:.2%}  ±20: {ov['within_20']:.2%}")
    print(f"  샘플 수: {ov['n_samples']}")

    print("\n=== Spatial / Temporal / Mixed 비교 ===")
    print(f"{'태그':<10} {'n':>6} {'MAE':>7} {'feat_acc':>10} {'a_acc':>8} {'b_acc':>8} {'±10':>7} {'±20':>7}")
    print("-" * 70)
    for tag in ["spatial", "temporal", "mixed"]:
        if tag not in results["per_tag"]:
            continue
        s = results["per_tag"][tag]
        print(
            f"{tag:<10} {s['n']:>6} {s['mae']:>7.2f} "
            f"{s['feature_acc']:>10.2%} {s['a_acc']:>8.2%} {s['b_acc']:>8.2%} "
            f"{s['within_10']:>7.2%} {s['within_20']:>7.2%}"
        )

    print("\n=== Feature별 MAE (내림차순 top-20) ===")
    pf = results["per_feature"]
    sorted_feats = sorted(pf.items(), key=lambda x: -x[1]["mae"])
    print(f"{'feature':<35} {'tag':<10} {'n':>5} {'MAE':>7} {'feat_acc':>10} {'a_acc':>7}")
    print("-" * 80)
    for fname, s in sorted_feats[:20]:
        print(
            f"{fname:<35} {s['tag']:<10} {s['n']:>5} {s['mae']:>7.2f} "
            f"{s['feature_acc']:>10.2%} {s['a_acc']:>7.2%}"
        )

    print("\n=== Feature별 MAE (오름차순 top-10, 잘 맞히는 것) ===")
    print(f"{'feature':<35} {'tag':<10} {'n':>5} {'MAE':>7} {'feat_acc':>10}")
    print("-" * 70)
    for fname, s in sorted_feats[-10:][::-1]:
        print(
            f"{fname:<35} {s['tag']:<10} {s['n']:>5} {s['mae']:>7.2f} "
            f"{s['feature_acc']:>10.2%}"
        )

    print("=" * 70)


def save_csv(results: Dict, output_dir: Path) -> None:
    """feature별 결과를 CSV로 저장."""
    import csv

    csv_path = output_dir / "feature_breakdown.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "feature", "tag", "n", "mae", "mae_std",
            "feature_acc", "a_acc", "b_acc", "within_10", "within_20",
        ])
        writer.writeheader()
        for feat_name, s in sorted(results["per_feature"].items(), key=lambda x: -x[1]["mae"]):
            writer.writerow({
                "feature": feat_name,
                "tag": s["tag"],
                "n": s["n"],
                "mae": round(s["mae"], 4),
                "mae_std": round(s["mae_std"], 4),
                "feature_acc": round(s["feature_acc"], 4),
                "a_acc": round(s["a_acc"], 4),
                "b_acc": round(s["b_acc"], 4),
                "within_10": round(s["within_10"], 4),
                "within_20": round(s["within_20"], 4),
            })
    logger.info(f"CSV 저장: {csv_path}")


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main() -> None:
    set_seed(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    output_dir = Path(CONFIG["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── mapping / hierarchy 로드 ───────────────────────────────────────────
    logger.info("[1] mapping/hierarchy 로드")
    with open(CONFIG["mapping_path"], encoding="utf-8") as f:
        mapping = json.load(f)
    with open(CONFIG["hierarchy_path"], encoding="utf-8") as f:
        hierarchy = json.load(f)

    h_index = build_hierarchy_index(hierarchy, mapping)
    logger.info(
        f"  그룹: {h_index['num_groups']}, feature: {h_index['num_features']}, "
        f"a_progress: {h_index['num_a_progress']}, b_progress: {h_index['num_b_progress']}"
    )

    # feature_id → 이름 역매핑 구성
    feature_id_to_name: Dict[int, str] = {
        v: k for k, v in h_index["feature_to_id"].items()
    }

    # ── 데이터셋 로드 & 필터링 ─────────────────────────────────────────────
    logger.info("[2] 데이터셋 로드")
    samples = load_dataset(
        CONFIG["dataset_root"],
        split="Training",
        cache=True,
    )
    logger.info(f"  총 샘플: {len(samples)}")

    items = filter_valid_samples_v2(samples, h_index, object_id=CONFIG.get("object_id"))
    logger.info(f"  유효 샘플: {len(items)}")

    # 학습과 동일한 val split 재현
    _, val_items = _stratified_split(items, val_ratio=CONFIG["val_ratio"], seed=CONFIG["seed"])
    logger.info(f"  Val 샘플: {len(val_items)}")

    val_ds = VideoHierarchicalDataset(
        val_items,
        t_slow=CONFIG["t_slow"],
        t_fast=CONFIG["t_fast"],
        slow_size=CONFIG["slow_size"],
        fast_size=CONFIG["fast_size"],
        late_bias=0.7,
        augment=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=True,
    )

    # ── 모델 로드 ──────────────────────────────────────────────────────────
    logger.info("[3] 모델 로드")
    model = SlowFastHierarchicalClassifier(
        num_groups=h_index["num_groups"],
        num_features=h_index["num_features"],
        num_a_progress=h_index["num_a_progress"],
        num_b_progress=h_index["num_b_progress"],
        feature_to_a=h_index["feature_to_a"],
        feature_to_b=h_index["feature_to_b"],
        group_to_features=h_index["group_to_features"],
        group_embed_dim=CONFIG["group_embed_dim"],
        feature_embed_dim=CONFIG["feature_embed_dim"],
        dropout=CONFIG["dropout"],
        leaf_to_negligence=h_index["leaf_to_negligence"],
    ).to(device)

    ckpt = torch.load(CONFIG["checkpoint_path"], map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    logger.info(f"  checkpoint epoch: {ckpt.get('epoch')}, val_mae: {ckpt.get('val_mae'):.2f}")

    # ── 평가 ───────────────────────────────────────────────────────────────
    logger.info("[4] feature별 breakdown 평가 시작")
    results = evaluate_with_breakdown(model, val_loader, device, h_index, feature_id_to_name)

    # ── 출력 & 저장 ────────────────────────────────────────────────────────
    print_summary(results)
    save_csv(results, output_dir)

    json_path = output_dir / "eval_breakdown.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"JSON 저장: {json_path}")


if __name__ == "__main__":
    main()
