"""Phase 18 Oracle 평가: GT label을 fact로 주입하여 rule engine 상한선 측정.

GT place + GT feature + GT type이 hierarchy에 존재하면 바로 매칭.
이 결과가 곧 rule engine의 이론적 상한선(upper bound)이다.

Level별 oracle 테스트:
  - Level 1: GT place + GT feature → leaf 후보 중 최적 매칭
  - Level 2: GT place + GT feature + GT type → 직접 lookup (ceiling)
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_loader import load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 18 Oracle 평가")
    parser.add_argument("--split", type=str, default="Validation")
    parser.add_argument(
        "--data_root", type=str,
        default=(
            "/data/cyclamen/repos/blackbox-analysis/data/"
            "095.교통사고_영상_데이터/01.데이터"
        ),
    )
    parser.add_argument("--mapping_path", type=str, default="configs/mapping.json")
    parser.add_argument("--hierarchy_path", type=str, default="configs/hierarchy.json")
    parser.add_argument(
        "--output_dir", type=str,
        default="/data/cyclamen/repos/202609/outputs/phase18_oracle",
    )
    return parser.parse_args()


def load_hierarchy_lookup(
    hierarchy_path: str, mapping_path: str
) -> Tuple[Dict, Dict[int, str], Dict[int, str], Dict[int, str]]:
    """hierarchy.json을 파싱하여 (object, place, feature) → leaf 리스트 매핑 생성."""
    with open(hierarchy_path, "r", encoding="utf-8") as f:
        hierarchy = json.load(f)
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    object_map = {int(k): v for k, v in mapping["object"].items()}
    place_map = {int(k): v for k, v in mapping["place"].items()}
    feature_map = {int(k): v for k, v in mapping["feature"].items()}

    # (object_name, place_name, feature_name) → [leaf, ...]
    # leaf = {"type": int, "neg_a": int, "neg_b": int, "A": str, "B": str}
    lookup: Dict[Tuple[str, str, str], List[Dict]] = {}

    for obj_name, places in hierarchy.items():
        for place_name, features in places.items():
            for feature_name, types in features.items():
                leaves = []
                for key, leaf in types.items():
                    if isinstance(leaf, dict) and "type" in leaf:
                        leaves.append({
                            "type": int(leaf["type"]),
                            "neg_a": int(leaf["negligence_A"]),
                            "neg_b": int(leaf["negligence_B"]),
                            "A": leaf.get("A", ""),
                            "B": leaf.get("B", ""),
                        })
                if leaves:
                    lookup[(obj_name, place_name, feature_name)] = leaves

    return lookup, object_map, place_map, feature_map


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 데이터 로드
    logger.info(f"데이터 로드 중: {args.split}")
    samples = load_dataset(data_root=args.data_root, split=args.split)

    # 차대차 + 1인칭 + 블랙박스 필터링
    car_samples = []
    for s in samples:
        v = s.video_label.get("video", {})
        if (int(v.get("accident_object", -1)) == 0
                and int(v.get("video_point_of_view", -1)) == 1
                and v.get("filming_way") == "bb"):
            car_samples.append(s)
    logger.info(f"차대차 1인칭 블랙박스: {len(car_samples)}건")

    # hierarchy lookup 생성
    lookup, object_map, place_map, feature_map = load_hierarchy_lookup(
        args.hierarchy_path, args.mapping_path
    )
    logger.info(f"Hierarchy lookup: {len(lookup)}개 (object, place, feature) 조합")

    # ============================================================
    # Level 2 Oracle: GT place + GT feature + GT type → 직접 lookup
    # ============================================================
    l2_errors_a: List[float] = []
    l2_errors_b: List[float] = []
    l2_by_place: Dict[str, List[float]] = defaultdict(list)
    l2_by_feature: Dict[str, List[float]] = defaultdict(list)
    l2_miss = 0
    l2_type_found = 0

    # ============================================================
    # Level 1 Oracle: GT place + GT feature → 후보 중 가장 가까운 leaf
    # ============================================================
    l1_errors_a: List[float] = []
    l1_errors_b: List[float] = []
    l1_by_place: Dict[str, List[float]] = defaultdict(list)
    l1_miss = 0

    # ============================================================
    # Level 0 Baseline: GT place만 → 같은 place의 모든 leaf 중 최빈값
    # ============================================================
    l0_errors_a: List[float] = []
    l0_miss = 0

    for s in car_samples:
        v = s.video_label.get("video", {})
        gt_neg_a = s.negligence_rate_a
        gt_neg_b = s.negligence_rate_b

        obj_id = int(v.get("accident_object", -1))
        place_id = int(v.get("accident_place", -1))
        feature_id = int(v.get("accident_place_feature", -1))
        gt_type = int(v.get("traffic_accident_type", -1))

        obj_name = object_map.get(obj_id, "")
        place_name = place_map.get(place_id, "")
        feature_name = feature_map.get(feature_id, "")

        # --- Level 2: GT type 직접 매칭 ---
        key = (obj_name, place_name, feature_name)
        leaves = lookup.get(key, [])
        if leaves:
            # GT type과 일치하는 leaf 찾기
            matched = [l for l in leaves if l["type"] == gt_type]
            if matched:
                pred = matched[0]
                err_a = abs(pred["neg_a"] - gt_neg_a)
                err_b = abs(pred["neg_b"] - gt_neg_b)
                l2_errors_a.append(err_a)
                l2_errors_b.append(err_b)
                l2_by_place[place_name].append(err_a)
                l2_by_feature[feature_name].append(err_a)
                l2_type_found += 1
            else:
                l2_miss += 1
                # type 미매칭 → 가장 가까운 leaf
                best = min(leaves, key=lambda l: abs(l["neg_a"] - gt_neg_a))
                l2_errors_a.append(abs(best["neg_a"] - gt_neg_a))
                l2_errors_b.append(abs(best["neg_b"] - gt_neg_b))
                l2_by_place[place_name].append(abs(best["neg_a"] - gt_neg_a))
                l2_by_feature[feature_name].append(abs(best["neg_a"] - gt_neg_a))
        else:
            l2_miss += 1
            l2_errors_a.append(abs(50 - gt_neg_a))
            l2_errors_b.append(abs(50 - gt_neg_b))

        # --- Level 1: GT place + feature → 가장 가까운 leaf ---
        if leaves:
            best = min(leaves, key=lambda l: abs(l["neg_a"] - gt_neg_a))
            err_a = abs(best["neg_a"] - gt_neg_a)
            l1_errors_a.append(err_a)
            l1_errors_b.append(abs(best["neg_b"] - gt_neg_b))
            l1_by_place[place_name].append(err_a)
        else:
            l1_miss += 1
            l1_errors_a.append(abs(50 - gt_neg_a))
            l1_errors_b.append(abs(50 - gt_neg_b))

        # --- Level 0: GT place만 → 같은 place의 모든 leaf 최빈값 ---
        place_leaves = [
            l for lk, ls in lookup.items() if lk[1] == place_name
            for l in ls
        ]
        if place_leaves:
            # 최빈값
            from collections import Counter
            counts = Counter(l["neg_a"] for l in place_leaves)
            modal_a = counts.most_common(1)[0][0]
            l0_errors_a.append(abs(modal_a - gt_neg_a))
        else:
            l0_miss += 1
            l0_errors_a.append(abs(50 - gt_neg_a))

    # 결과 출력
    n = len(car_samples)
    logger.info("=" * 60)
    logger.info("Phase 18 Oracle 평가 결과")
    logger.info("=" * 60)
    logger.info(f"총 샘플: {n}건")
    logger.info("")

    l0_mae = np.mean(l0_errors_a) if l0_errors_a else 0.0
    l1_mae = np.mean(l1_errors_a) if l1_errors_a else 0.0
    l2_mae = np.mean(l2_errors_a) if l2_errors_a else 0.0

    logger.info(f"[Level 0] GT place만 (최빈값):     MAE={l0_mae:.2f} (miss={l0_miss})")
    logger.info(f"[Level 1] GT place+feature (최근접): MAE={l1_mae:.2f} (miss={l1_miss})")
    logger.info(f"[Level 2] GT place+feature+type:     MAE={l2_mae:.2f} (type_found={l2_type_found}, miss={l2_miss})")
    logger.info("")

    # Level 2 place별 MAE
    logger.info("--- Level 2: Place별 MAE ---")
    for place, errs in sorted(l2_by_place.items(), key=lambda x: -np.mean(x[1])):
        logger.info(f"  {place}: MAE={np.mean(errs):.2f} (n={len(errs)})")

    logger.info("")
    logger.info("--- Level 2: Feature별 MAE (상위 15개) ---")
    sorted_features = sorted(l2_by_feature.items(), key=lambda x: -len(x[1]))[:15]
    for feat, errs in sorted_features:
        logger.info(f"  {feat}: MAE={np.mean(errs):.2f} (n={len(errs)})")

    # 요약 JSON 저장
    summary = {
        "total_samples": n,
        "level_0_mae": round(l0_mae, 2),
        "level_1_mae": round(l1_mae, 2),
        "level_2_mae": round(l2_mae, 2),
        "level_2_type_found": l2_type_found,
        "level_2_miss": l2_miss,
        "level_2_place_mae": {
            p: round(np.mean(e), 2) for p, e in l2_by_place.items()
        },
        "level_2_feature_mae": {
            f: round(np.mean(e), 2) for f, e in l2_by_feature.items()
        },
    }
    summary_path = output_dir / "phase18_oracle_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"\n요약 저장: {summary_path}")


if __name__ == "__main__":
    main()
