"""Phase 4: CV Feature Scoring 기반 과실비율 예측.

블랙박스 영상에서 CV로 binary feature를 자동 추출하고,
hierarchy.json의 leaf node와 매칭하여 과실비율(negligence_A/B)을 예측한다.

프로세스:
    1. AIHUB 데이터셋 로드
    2. FeatureScorer 초기화 (YOLOv8 + OpenCV)
    3. 각 영상에서 binary feature 추출
    4. hierarchy lookup → 과실비율 예측
    5. MAE 평가 (GT negligence_rate_a/b와 비교)
    6. 결과 저장

사용법:
    python phase4_feature_scoring.py --config configs/base.yaml
    python phase4_feature_scoring.py --config configs/base.yaml --sample-count 20
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import yaml

sys.path.insert(0, str(Path(__file__).parent))

from data.dataset_loader import get_sample_info, load_dataset
from models.feature_scorer import FeatureScorer


def load_config(config_path: str) -> dict:
    """YAML 설정 파일 로드."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_metrics(results: List[Dict]) -> Dict:
    """결과 리스트에서 집계 메트릭을 계산한다.

    Args:
        results: 샘플별 결과 dict 리스트. 각 항목에 아래 필드 필요:
            - pred_negligence_a (int): 예측 과실비율 A
            - gt_negligence_a (int): GT 과실비율 A
            - pred_negligence_b (int): 예측 과실비율 B
            - gt_negligence_b (int): GT 과실비율 B
            - pred_type (int|None): 예측 사고 유형 코드
            - gt_type (int): GT 사고 유형 코드

    Returns:
        집계 메트릭 dict.
    """
    valid = [r for r in results if "error" not in r]
    if not valid:
        return {"total": len(results), "valid": 0}

    mae_a_list = [abs(r["pred_negligence_a"] - r["gt_negligence_a"]) for r in valid]
    mae_b_list = [abs(r["pred_negligence_b"] - r["gt_negligence_b"]) for r in valid]
    mae_a = sum(mae_a_list) / len(mae_a_list)
    mae_b = sum(mae_b_list) / len(mae_b_list)

    exact_a = sum(1 for r in valid if r["pred_negligence_a"] == r["gt_negligence_a"])
    within_10_a = sum(
        1 for r in valid if abs(r["pred_negligence_a"] - r["gt_negligence_a"]) <= 10
    )
    within_20_a = sum(
        1 for r in valid if abs(r["pred_negligence_a"] - r["gt_negligence_a"]) <= 20
    )

    type_correct = sum(
        1 for r in valid
        if r.get("pred_type") is not None and r["pred_type"] == r["gt_type"]
    )

    return {
        "total_samples": len(results),
        "valid_samples": len(valid),
        "mae_negligence_a": round(mae_a, 2),
        "mae_negligence_b": round(mae_b, 2),
        "exact_match_rate_a": round(exact_a / len(valid), 4),
        "within_10_accuracy_a": round(within_10_a / len(valid), 4),
        "within_20_accuracy_a": round(within_20_a / len(valid), 4),
        "type_accuracy": round(type_correct / len(valid), 4),
        # baseline: 18개 unique negligence 값 중 random 선택 시 MAE ≈ 25~30
        "random_baseline_mae": 27.0,
        "random_baseline_type_acc": round(1 / 434, 4),
    }


def main() -> None:
    """Phase 4 메인 실행 함수."""
    parser = argparse.ArgumentParser(
        description="Phase 4: CV Feature Scoring & Negligence Prediction"
    )
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--sample-count", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    dataset_config = config["dataset"]
    output_config = config["output"]
    output_dir = Path(args.output_dir or output_config["backup"])
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Phase 4: CV Feature Scoring & Negligence Prediction")
    print("=" * 70)

    # 1. 데이터셋 로드
    print("\n[Step 1] AIHUB 데이터셋 로드 중...")
    dataset = load_dataset(
        dataset_config["root"],
        split=dataset_config["split"],
        exclude_list=dataset_config.get("exclude_list"),
    )
    print(f"  ✓ {len(dataset)} 샘플 로드 완료")

    if args.sample_count:
        dataset = dataset[: args.sample_count]
        print(f"  (테스트용 샘플 제한: {len(dataset)}개)")

    # 2. FeatureScorer 초기화
    print("\n[Step 2] FeatureScorer 초기화 중...")
    scorer = FeatureScorer(
        hierarchy_path=config["config_refs"]["hierarchy"],
        mapping_path=config["config_refs"]["mapping"],
        yolo_model_name="yolov8n.pt",
        conf_threshold=0.35,
    )
    print("  ✓ FeatureScorer 준비 완료")

    # 3. Feature 추출 + 과실비율 예측
    print(f"\n[Step 3] Feature 추출 및 과실비율 예측 중... ({len(dataset)}개)")

    all_results = []
    for idx, sample in enumerate(dataset):
        if (idx + 1) % max(1, len(dataset) // 10) == 0:
            print(f"  [{idx + 1}/{len(dataset)}] 처리 중...")
            sys.stdout.flush()

        info = get_sample_info(sample)
        video_path = info.get("video_path", "")
        object_id = info.get("accident_object", -1)
        place_id = info.get("accident_place", -1)
        gt_type = info.get("accident_type")
        gt_neg_a = info.get("negligence_rate_a", 50)
        gt_neg_b = info.get("negligence_rate_b", 50)

        try:
            features = scorer.extract_features(video_path)
            pred_type, pred_neg_a, pred_neg_b, confidence = scorer.predict(
                features, object_id, place_id
            )

            all_results.append({
                "sample_id": info.get("video_name", "unknown"),
                "gt_type": gt_type,
                "gt_negligence_a": gt_neg_a,
                "gt_negligence_b": gt_neg_b,
                "gt_object": object_id,
                "gt_place": place_id,
                "features": features,
                "pred_type": pred_type,
                "pred_negligence_a": pred_neg_a,
                "pred_negligence_b": pred_neg_b,
                "confidence": confidence,
                "mae_a": abs(pred_neg_a - gt_neg_a),
                "mae_b": abs(pred_neg_b - gt_neg_b),
                "type_correct": (
                    int(pred_type) == int(gt_type)
                    if pred_type is not None and gt_type is not None
                    else False
                ),
            })

        except Exception as e:
            print(f"  경고: 샘플 {idx} 처리 실패 - {str(e)[:80]}")
            all_results.append({
                "sample_id": info.get("video_name", "unknown"),
                "gt_type": gt_type,
                "gt_negligence_a": gt_neg_a,
                "gt_negligence_b": gt_neg_b,
                "error": str(e),
            })

    # 4. 평가
    print("\n[Step 4] 성능 평가 중...")
    metrics = compute_metrics(all_results)

    print(f"  전체 샘플:         {metrics['total_samples']}")
    print(f"  유효 샘플:         {metrics.get('valid_samples', 0)}")
    print(f"  MAE (negligence_A): {metrics.get('mae_negligence_a', 'N/A'):.2f}  "
          f"(random baseline ≈ {metrics.get('random_baseline_mae', 27):.1f})")
    print(f"  MAE (negligence_B): {metrics.get('mae_negligence_b', 'N/A'):.2f}")
    print(f"  정확 매칭률 (A):   {metrics.get('exact_match_rate_a', 0):.4f}")
    print(f"  ±10 이내 정확도:   {metrics.get('within_10_accuracy_a', 0):.4f}")
    print(f"  ±20 이내 정확도:   {metrics.get('within_20_accuracy_a', 0):.4f}")
    print(f"  type 분류 정확도:  {metrics.get('type_accuracy', 0):.4f}  "
          f"(random ≈ {metrics.get('random_baseline_type_acc', 0):.4f})")

    # 5. 결과 저장
    print("\n[Step 5] 결과 저장 중...")
    output_file = output_dir / "phase4_output.json"
    eval_file = output_dir / "phase4_eval.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"  ✓ {output_file}")

    with open(eval_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"  ✓ {eval_file}")

    print("\n" + "=" * 70)
    print("Phase 4 완료!")
    print("=" * 70)


if __name__ == "__main__":
    main()
