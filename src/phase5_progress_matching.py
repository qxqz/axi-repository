"""Phase 5: 행동 기반 과실비율 예측 파이프라인.

라벨의 vehicle_a/b_progress_info(행동 코드)와 isObjectA/B(시점 정보)를 활용하여
hierarchy leaf와 직접 매칭하는 방식으로 과실비율을 예측한다.

필터링 기준:
    - filming_way=bb (블랙박스)만 사용 (cc=CCTV 제외)
    - video_point_of_view=1 (1인칭, 촬영자=사고 당사자)만 사용
    - 이미지 라벨에서 isObjectA 또는 isObjectB 중 하나라도 True인 샘플만 사용

시점 결정:
    - isObjectA=True → 촬영자=B (상대방 A가 찍힘)
    - isObjectB=True → 촬영자=A (상대방 B가 찍힘)
    - 둘 다 True → 양쪽 모두 찍힘 → isObjectB 우선 (촬영자=A)

실행:
    python src/phase5_progress_matching.py --config configs/base.yaml
    python src/phase5_progress_matching.py --config configs/base.yaml --sample-count 50
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

# 프로젝트 루트를 sys.path에 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_loader import AccidentSample, load_dataset
from src.models.feature_scorer import FeatureScorer
from src.models.progress_matcher import ProgressMatcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# 유틸리티
# ------------------------------------------------------------------

def load_config(config_path: str) -> Dict:
    """YAML 설정 파일 로드."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def determine_ego_is_a(image_labels: List[Dict]) -> Optional[bool]:
    """이미지 라벨에서 촬영자가 A인지 B인지 결정한다.

    isObjectB=True → 촬영자=A (A가 상대방을 찍음), 반환값 True.
    isObjectA=True → 촬영자=B (B가 상대방을 찍음), 반환값 False.
    isObjectB와 isObjectA 둘 다 True → isObjectB 우선 (촬영자=A).
    둘 다 없음 → None (스킵).

    Args:
        image_labels: 해당 샘플의 이미지 라벨 리스트.

    Returns:
        True=촬영자A, False=촬영자B, None=불명확(스킵).
    """
    has_object_a = False
    has_object_b = False

    for frame_label in image_labels:
        for obj in frame_label.get("objects", []):
            if obj.get("isObjectA", False):
                has_object_a = True
            if obj.get("isObjectB", False):
                has_object_b = True
        # 조기 종료
        if has_object_a and has_object_b:
            break

    if has_object_b:
        return True   # isObjectB 찍힘 → 촬영자=A
    if has_object_a:
        return False  # isObjectA 찍힘 → 촬영자=B
    return None       # 불명확


def filter_valid_samples(
    samples: List[AccidentSample],
) -> Tuple[List[Tuple[AccidentSample, bool]], Dict]:
    """유효 샘플 필터링 및 시점 결정.

    조건:
        1. filming_way=bb
        2. video_point_of_view=1
        3. isObjectA 또는 isObjectB 존재

    Args:
        samples: 전체 AccidentSample 리스트.

    Returns:
        (유효 샘플 리스트, 통계 dict)
        유효 샘플 리스트: [(sample, ego_is_a), ...]
    """
    stats = {
        "total": len(samples),
        "excluded_cc": 0,
        "excluded_pov3": 0,
        "excluded_no_viewpoint": 0,
        "valid": 0,
    }
    valid = []

    for sample in samples:
        v = sample.video_label.get("video", {})
        filming_way = v.get("filming_way", "bb")
        pov = v.get("video_point_of_view", 1)

        # cc 제외
        if filming_way != "bb":
            stats["excluded_cc"] += 1
            continue
        # pov=3 (3인칭) 제외
        if pov != 1:
            stats["excluded_pov3"] += 1
            continue

        # 시점 결정
        ego_is_a = determine_ego_is_a(sample.image_labels)
        if ego_is_a is None:
            stats["excluded_no_viewpoint"] += 1
            continue

        valid.append((sample, ego_is_a))
        stats["valid"] += 1

    return valid, stats


def compute_metrics(results: List[Dict]) -> Dict:
    """평가 지표를 계산한다.

    Args:
        results: 샘플별 예측 결과 리스트.

    Returns:
        집계 메트릭 dict.
    """
    import numpy as np

    mae_a = float(np.mean([r["mae_a"] for r in results]))
    mae_b = float(np.mean([r["mae_b"] for r in results]))
    exact_match = float(np.mean([r["mae_a"] == 0 for r in results]))
    within_10 = float(np.mean([r["mae_a"] <= 10 for r in results]))
    within_20 = float(np.mean([r["mae_a"] <= 20 for r in results]))
    type_acc = float(np.mean([r["type_correct"] for r in results]))

    # confidence별 MAE
    conf_mae: Dict[float, List[float]] = {}
    for r in results:
        c = round(r["confidence"], 2)
        conf_mae.setdefault(c, []).append(r["mae_a"])
    conf_summary = {
        str(c): round(float(np.mean(v)), 2)
        for c, v in sorted(conf_mae.items(), reverse=True)
        if len(v) >= 10
    }

    return {
        "total_samples": len(results),
        "mae_negligence_a": round(mae_a, 2),
        "mae_negligence_b": round(mae_b, 2),
        "exact_match_rate_a": round(exact_match, 4),
        "within_10_accuracy_a": round(within_10, 4),
        "within_20_accuracy_a": round(within_20, 4),
        "type_accuracy": round(type_acc, 4),
        "confidence_mae_summary": conf_summary,
        "random_baseline_mae": 27.0,
        "random_baseline_type_acc": 0.0023,
    }


# ------------------------------------------------------------------
# 메인 파이프라인
# ------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5: 행동 기반 과실비율 예측")
    parser.add_argument("--config", default="configs/base.yaml", help="설정 파일 경로")
    parser.add_argument("--sample-count", type=int, default=None, help="처리할 샘플 수 (디버그용)")
    parser.add_argument("--output-dir", default=None, help="결과 저장 디렉토리")
    parser.add_argument(
        "--mode",
        choices=["label", "cv"],
        default="label",
        help="label: 라벨 행동 코드 사용 (상한선), cv: CV feature 자동 추출 (실제 자동화)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    dataset_cfg = config["dataset"]
    output_cfg = config["output"]

    output_dir = Path(args.output_dir or output_cfg.get("backup", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    mode = args.mode
    print("=" * 70)
    print(f"Phase 5: 행동 기반 과실비율 예측 (mode={mode})")
    print("=" * 70)

    # Step 1: 데이터셋 로드
    print("\n[Step 1] AIHUB 데이터셋 로드 중...")
    samples = load_dataset(
        data_root=dataset_cfg["root"],
        split=dataset_cfg.get("split", "Training"),
        exclude_list=dataset_cfg.get("exclude_list"),
        cache=True,
    )
    print(f"  ✓ {len(samples)} 샘플 로드 완료")

    # Step 2: 유효 샘플 필터링
    print("\n[Step 2] 유효 샘플 필터링 중...")
    valid_samples, filter_stats = filter_valid_samples(samples)
    print(f"  전체:              {filter_stats['total']:>6}")
    print(f"  cc 제외:           {filter_stats['excluded_cc']:>6}")
    print(f"  pov=3 제외:        {filter_stats['excluded_pov3']:>6}")
    print(f"  시점불명 제외:     {filter_stats['excluded_no_viewpoint']:>6}")
    print(f"  유효 샘플:         {filter_stats['valid']:>6}")

    if args.sample_count:
        valid_samples = valid_samples[: args.sample_count]
        print(f"  (디버그) {args.sample_count}개로 제한")

    # Step 3: 모델 초기화
    print("\n[Step 3] 모델 초기화 중...")
    config_refs = config.get("config_refs", {})
    matcher = ProgressMatcher(
        hierarchy_path=config_refs.get("hierarchy", "configs/hierarchy.json"),
        mapping_path=config_refs.get("mapping", "configs/mapping.json"),
    )
    print("  ✓ ProgressMatcher 준비 완료")

    scorer: Optional[FeatureScorer] = None
    if mode == "cv":
        scorer = FeatureScorer(
            hierarchy_path=config_refs.get("hierarchy", "configs/hierarchy.json"),
            mapping_path=config_refs.get("mapping", "configs/mapping.json"),
        )
        print("  ✓ FeatureScorer 준비 완료")

    # Step 4: 예측
    print(f"\n[Step 4] 과실비율 예측 중... ({len(valid_samples)}개, mode={mode})")
    results = []
    log_interval = max(1, len(valid_samples) // 10)

    for i, (sample, ego_is_a) in enumerate(valid_samples):
        if (i + 1) % log_interval == 0:
            print(f"  [{i + 1}/{len(valid_samples)}] 처리 중...")

        v = sample.video_label.get("video", {})
        object_id = int(v.get("accident_object", 0))
        place_id = int(v.get("accident_place", 0))
        gt_a = sample.negligence_rate_a
        gt_b = sample.negligence_rate_b
        gt_type = v.get("traffic_accident_type")

        if mode == "label":
            # 라벨 행동 코드 직접 사용 (상한선)
            a_code = v.get("vehicle_a_progress_info")
            b_code = v.get("vehicle_b_progress_info")
            ego_code = a_code if ego_is_a else b_code
            opp_code = b_code if ego_is_a else a_code

            if ego_code is None:
                continue

            pred_type, neg_a, neg_b, conf = matcher.match(
                object_id=object_id,
                place_id=place_id,
                ego_progress_code=int(ego_code),
                ego_is_a=ego_is_a,
                opponent_progress_code=int(opp_code) if opp_code is not None else None,
                ego_signal=None,
            )
            cv_features = None

        else:
            # CV feature 자동 추출
            assert scorer is not None
            cv_features = scorer.extract_features(sample.video_path)
            pred_type, neg_a, neg_b, conf = matcher.match_by_cv(
                object_id=object_id,
                place_id=place_id,
                ego_is_a=ego_is_a,
                cv_features=cv_features,
            )
            ego_code = None
            opp_code = None

        results.append({
            "sample_id": sample.video_name,
            "mode": mode,
            "ego_is_a": ego_is_a,
            "gt_type": gt_type,
            "gt_negligence_a": gt_a,
            "gt_negligence_b": gt_b,
            "gt_object": object_id,
            "gt_place": place_id,
            "cv_features": cv_features,
            "pred_type": pred_type,
            "pred_negligence_a": neg_a,
            "pred_negligence_b": neg_b,
            "confidence": conf,
            "mae_a": abs(neg_a - gt_a),
            "mae_b": abs(neg_b - gt_b),
            "type_correct": pred_type == gt_type,
        })

    print(f"  ✓ {len(results)}개 예측 완료")

    # Step 5: 평가
    print("\n[Step 5] 성능 평가 중...")
    if not results:
        print("  ERROR: 유효한 예측 결과 없음")
        return

    metrics = compute_metrics(results)
    print(f"  전체 샘플:         {metrics['total_samples']}")
    print(f"  MAE (negligence_A): {metrics['mae_negligence_a']:.4f}  (random baseline ≈ 27.0)")
    print(f"  MAE (negligence_B): {metrics['mae_negligence_b']:.4f}")
    print(f"  정확 매칭률 (A):   {metrics['exact_match_rate_a']:.4f}")
    print(f"  ±10 이내 정확도:   {metrics['within_10_accuracy_a']:.4f}")
    print(f"  ±20 이내 정확도:   {metrics['within_20_accuracy_a']:.4f}")
    print(f"  type 분류 정확도:  {metrics['type_accuracy']:.4f}  (random ≈ 0.0023)")

    # 디버그 모드 시 샘플별 출력
    if args.sample_count and args.sample_count <= 50:
        print("\n  === 샘플별 예측 결과 ===")
        for r in results[:20]:
            ego_slot = "A" if r["ego_is_a"] else "B"
            print(
                f"  [{ego_slot}] pred={r['pred_negligence_a']}, gt={r['gt_negligence_a']}, "
                f"err={r['mae_a']}, conf={r['confidence']:.2f}, "
                f"type_ok={r['type_correct']}"
            )

    # Step 6: 저장
    print("\n[Step 6] 결과 저장 중...")
    suffix = "cv" if mode == "cv" else "label"
    output_path = output_dir / f"phase5_{suffix}_output.json"
    eval_path = output_dir / f"phase5_{suffix}_eval.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"  ✓ {output_path}")
    print(f"  ✓ {eval_path}")

    print("\n" + "=" * 70)
    print(f"Phase 5 완료! (mode={mode})")
    print("=" * 70)

    # Slurm 로그용 최종 출력
    print(f"\n=== Phase 5 평가 결과 (mode={mode}) ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
