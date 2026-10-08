"""Phase 21: Object Tracking 기반 Fact-Based Pipeline 평가.

Phase 18 대비 변경점:
- FactExtractor.extract()에 image_labels 전달 → ObjectTracker 활성화
- opponent_direction, opponent_motion, ego_motion_refined, collision_point 추가

실행:
    sbatch scripts/phase21_eval_slurm.sh
"""

import argparse
import csv
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_loader import load_dataset
from src.models.fact_extractor import FactExtractor
from src.models.rule_engine import RuleEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 21 Object Tracking 평가")
    parser.add_argument(
        "--split", type=str, default="Validation",
        help="데이터셋 split (Training/Validation)",
    )
    parser.add_argument(
        "--data_root", type=str,
        default=(
            "/data/cyclamen/repos/blackbox-analysis/data/"
            "095.교통사고_영상_데이터/01.데이터"
        ),
    )
    parser.add_argument("--mapping_path", type=str, default="configs/mapping.json")
    parser.add_argument("--hierarchy_path", type=str, default="configs/hierarchy.json")
    parser.add_argument("--rules_path", type=str, default="configs/rules.json")
    parser.add_argument("--yolo_model", type=str, default="yolov8n.pt")
    parser.add_argument(
        "--output_dir", type=str,
        default="/data/cyclamen/repos/202609/outputs/phase21",
    )
    parser.add_argument("--max_samples", type=int, default=0, help="0=전체")
    parser.add_argument(
        "--ego_is_a", action="store_true", default=True,
        help="촬영자를 A로 간주 (기본값)",
    )
    parser.add_argument(
        "--no_object_tracker", action="store_true", default=False,
        help="ObjectTracker 비활성화 (Phase 18 비교용)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    use_tracker = not args.no_object_tracker
    mode_str = "Phase21(+ObjectTracker)" if use_tracker else "Phase18(baseline)"
    logger.info(f"모드: {mode_str}")

    # 데이터 로드
    logger.info(f"데이터 로드 중: {args.split}")
    samples = load_dataset(data_root=args.data_root, split=args.split)

    # 차대차 + 1인칭 블랙박스 필터링
    car_samples = []
    for s in samples:
        v = s.video_label.get("video", {})
        if (int(v.get("accident_object", -1)) == 0
                and int(v.get("video_point_of_view", -1)) == 1
                and v.get("filming_way") == "bb"):
            car_samples.append(s)
    logger.info(f"차대차 1인칭 블랙박스: {len(car_samples)}건")

    if args.max_samples > 0:
        car_samples = car_samples[:args.max_samples]
        logger.info(f"max_samples={args.max_samples}건으로 제한")

    # 모듈 초기화
    extractor = FactExtractor(
        hierarchy_path=args.hierarchy_path,
        mapping_path=args.mapping_path,
        yolo_model_name=args.yolo_model,
        use_object_tracker=use_tracker,
    )
    engine = RuleEngine(
        hierarchy_path=args.hierarchy_path,
        mapping_path=args.mapping_path,
        rules_path=args.rules_path,
    )

    # 매핑 로드
    with open(args.mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    place_map = {int(k): v for k, v in mapping["place"].items()}
    feature_map = {int(k): v for k, v in mapping["feature"].items()}

    # 평가 루프
    results: List[Dict] = []
    errors_by_place: Dict[str, List[float]] = defaultdict(list)
    errors_by_feature: Dict[str, List[float]] = defaultdict(list)
    all_errors: List[float] = []
    all_errors_b: List[float] = []
    confidences: List[float] = []
    unresolved_counts: Dict[str, int] = defaultdict(int)
    correct_type = 0
    total_processed = 0

    # fact 분포 집계
    fact_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    start_time = time.time()

    for i, sample in enumerate(car_samples):
        video_path = sample.video_path
        label = sample.video_label
        gt_neg_a = sample.negligence_rate_a
        gt_neg_b = sample.negligence_rate_b

        video_info = label.get("video", {})
        object_id = video_info.get("accident_object", 0)
        place_id = video_info.get("accident_place", 0)
        feature_id = video_info.get("accident_place_feature", -1)
        gt_type = video_info.get("traffic_accident_type", -1)

        place_name = place_map.get(place_id, f"place_{place_id}")
        feature_name = feature_map.get(feature_id, f"feature_{feature_id}")

        # fact 추출 (image_labels 전달)
        try:
            fact_bundle = extractor.extract(
                video_path,
                place_id=place_id,
                image_labels=sample.image_labels if use_tracker else None,
            )
        except Exception as e:
            logger.warning(f"[{i}] fact 추출 실패: {sample.video_name} - {e}")
            continue

        # fact 분포 집계
        for fact_key in ["ego_motion", "opponent_direction", "opponent_motion",
                         "collision_point", "signal_color"]:
            val = fact_bundle.get(fact_key)
            if val is not None:
                fact_counts[fact_key][str(val)] += 1

        # 규칙 엔진 추론
        result = engine.infer(
            fact_bundle=fact_bundle,
            object_id=object_id,
            place_id=place_id,
            ego_is_a=args.ego_is_a,
        )

        pred_neg_a = result["negligence_A"]
        pred_neg_b = result["negligence_B"]
        pred_type = result["predicted_type"]
        confidence = result["confidence"]

        error_a = abs(pred_neg_a - gt_neg_a)
        error_b = abs(pred_neg_b - gt_neg_b)
        all_errors.append(error_a)
        all_errors_b.append(error_b)
        errors_by_place[place_name].append(error_a)
        errors_by_feature[feature_name].append(error_a)
        confidences.append(confidence)

        if pred_type is not None and pred_type == gt_type:
            correct_type += 1

        for uf in result.get("unresolved_facts", []):
            unresolved_counts[uf] += 1

        total_processed += 1

        results.append({
            "video": sample.video_name,
            "place": place_name,
            "feature": feature_name,
            "gt_type": gt_type,
            "pred_type": pred_type,
            "gt_neg_a": gt_neg_a,
            "pred_neg_a": pred_neg_a,
            "error_a": error_a,
            "confidence": confidence,
            "facts": fact_bundle.to_dict(),
            "derived": result.get("derived_facts", {}),
        })

        if (i + 1) % 50 == 0:
            elapsed = time.time() - start_time
            running_mae = np.mean(all_errors)
            logger.info(
                f"[{i+1}/{len(car_samples)}] "
                f"MAE={running_mae:.2f} | "
                f"처리시간={elapsed:.0f}s ({elapsed/(i+1):.1f}s/건)"
            )

    elapsed_total = time.time() - start_time

    # 결과 집계
    mae_a = np.mean(all_errors) if all_errors else 0.0
    mae_b = np.mean(all_errors_b) if all_errors_b else 0.0
    type_acc = correct_type / total_processed if total_processed > 0 else 0.0
    mean_conf = np.mean(confidences) if confidences else 0.0
    within_10 = np.mean([e <= 10 for e in all_errors]) if all_errors else 0.0
    within_20 = np.mean([e <= 20 for e in all_errors]) if all_errors else 0.0

    logger.info("=" * 60)
    logger.info(f"{mode_str} 평가 결과")
    logger.info("=" * 60)
    logger.info(f"총 처리: {total_processed}건 / {len(car_samples)}건")
    logger.info(f"총 시간: {elapsed_total:.0f}s ({elapsed_total/max(total_processed,1):.1f}s/건)")
    logger.info(f"MAE (A): {mae_a:.2f}")
    logger.info(f"MAE (B): {mae_b:.2f}")
    logger.info(f"Within 10: {within_10:.4f}")
    logger.info(f"Within 20: {within_20:.4f}")
    logger.info(f"Type Exact Match: {type_acc:.4f} ({correct_type}/{total_processed})")
    logger.info(f"Mean Confidence: {mean_conf:.4f}")

    # fact 분포 출력
    logger.info("")
    logger.info("--- Fact 분포 ---")
    for fact_key, dist in sorted(fact_counts.items()):
        logger.info(f"  {fact_key}: {dict(dist)}")

    # place별 MAE
    logger.info("")
    logger.info("--- Place별 MAE ---")
    for place, errs in sorted(errors_by_place.items(), key=lambda x: -np.mean(x[1])):
        logger.info(f"  {place}: MAE={np.mean(errs):.2f} (n={len(errs)})")

    # feature별 MAE (상위 15개)
    logger.info("")
    logger.info("--- Feature별 MAE (상위 15개) ---")
    sorted_features = sorted(
        errors_by_feature.items(), key=lambda x: -len(x[1]),
    )[:15]
    for feat, errs in sorted_features:
        logger.info(f"  {feat}: MAE={np.mean(errs):.2f} (n={len(errs)})")

    # HITL 필요 비율
    logger.info("")
    logger.info("--- Unresolved Facts (HITL 필요) ---")
    for uf, cnt in sorted(unresolved_counts.items(), key=lambda x: -x[1]):
        logger.info(f"  {uf}: {cnt}건 ({cnt/total_processed*100:.1f}%)")

    # 상세 결과 CSV 저장
    csv_path = output_dir / "phase21_eval_detail.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "video", "place", "feature", "gt_type", "pred_type",
                "gt_neg_a", "pred_neg_a", "error_a", "confidence",
            ],
        )
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in writer.fieldnames})
    logger.info(f"상세 결과 저장: {csv_path}")

    # 요약 JSON 저장
    summary = {
        "mode": mode_str,
        "total_processed": total_processed,
        "mae_a": round(mae_a, 2),
        "mae_b": round(mae_b, 2),
        "within_10": round(within_10, 4),
        "within_20": round(within_20, 4),
        "type_accuracy": round(type_acc, 4),
        "mean_confidence": round(mean_conf, 4),
        "elapsed_seconds": round(elapsed_total, 1),
        "per_sample_seconds": round(elapsed_total / max(total_processed, 1), 1),
        "place_mae": {
            p: round(np.mean(e), 2) for p, e in errors_by_place.items()
        },
        "fact_distribution": {
            k: dict(v) for k, v in fact_counts.items()
        },
        "unresolved_facts": dict(unresolved_counts),
    }
    summary_path = output_dir / "phase21_eval_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"요약 저장: {summary_path}")


if __name__ == "__main__":
    main()
