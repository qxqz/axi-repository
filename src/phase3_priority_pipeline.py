"""Phase 3: 선/후진입 자동 판단 기반 사고 유형 분류.

교차로 사고(사거리교차로신호등없음) 샘플에 대해
YOLOv8로 선/후진입 여부를 자동 판단하고 과실비율 매핑 성능을 평가한다.

프로세스:
    1. AIHUB 데이터셋 로드
    2. 선/후진입이 과실에 영향을 주는 케이스 필터링
    3. 각 영상에서 PriorityDetector로 선/후진입 판단
    4. AccidentTypeMapper.map_to_code(priority=...) 로 사고 유형 예측
    5. 평가 (priority 판단 정확도 + 사고 유형 분류 정확도)
    6. 결과 저장

사용법:
    python phase3_priority_pipeline.py --config configs/base.yaml
    python phase3_priority_pipeline.py --config configs/base.yaml --sample-count 20
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import yaml

sys.path.insert(0, str(Path(__file__).parent))

from data.dataset_loader import get_sample_info, load_dataset
from models.priority_detector import PriorityDetector
from models.type_mapper import AccidentTypeMapper

# 선/후진입이 과실에 영향을 주는 place 코드
# mapping.json 기준: 사거리교차로신호등없음 = 1
PRIORITY_PLACE_IDS = {1}  # 사거리교차로신호등없음

# 해당 케이스의 GT type 코드 집합 (hierarchy에서 추출한 30개)
# 차대차 + 차대이륜차, 사거리교차로신호등없음, 선/후진입 포함 leaf
PRIORITY_TYPES = {
    22, 23, 28, 29,          # 차대차 동일폭도로
    33, 34, 38, 39, 41, 42,  # 차대차 대로와소로
    222, 223, 226, 227, 228, 229, 238, 239,  # 차대이륜차 동일폭도로
    241, 242, 243, 244, 247, 248, 249, 250, 258, 259, 261, 262,  # 차대이륜차 대로와소로
}

# priority 판단을 위한 GT 정보: type -> expected_priority
# A가 선진입인 leaf: leaf_A에 "선진입" 포함
# B가 선진입인 leaf: leaf_B에 "선진입" 포함
# hierarchy에서 추출 (type: "A" or "B")
GT_PRIORITY_MAP: Dict[int, str] = {
    # 차대차 동일폭도로
    22: "B", 23: "A", 28: "B", 29: "A",
    # 차대차 대로와소로
    33: "B", 34: "A", 38: "B", 39: "A", 41: "B", 42: "A",
    # 차대이륜차 동일폭도로
    222: "A", 223: "B", 226: "A", 227: "A", 228: "B", 229: "B", 238: "A", 239: "B",
    # 차대이륜차 대로와소로
    241: "A", 242: "A", 243: "B", 244: "B",
    247: "A", 248: "A", 249: "B", 250: "B",
    258: "A", 259: "B", 261: "A", 262: "B",
}


def load_config(config_path: str) -> dict:
    """YAML 설정 파일 로드."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    """Phase 3 메인 실행 함수."""
    parser = argparse.ArgumentParser(
        description="Phase 3: Priority Detection & Accident Type Classification"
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
    print("Phase 3: Priority Detection & Accident Type Classification")
    print("=" * 70)

    # 1. 데이터셋 로드
    print("\n[Step 1] AIHUB 데이터셋 로드 중...")
    dataset = load_dataset(
        dataset_config["root"],
        split=dataset_config["split"],
        exclude_list=dataset_config.get("exclude_list"),
    )
    print(f"  ✓ {len(dataset)} 샘플 로드 완료")

    # 2. 선/후진입 케이스 필터링
    print("\n[Step 2] 선/후진입 관련 케이스 필터링 중...")
    priority_samples = []
    for sample in dataset:
        info = get_sample_info(sample)
        place_id = info.get("accident_place", -1)
        gt_type = info.get("accident_type")
        if place_id in PRIORITY_PLACE_IDS and gt_type in PRIORITY_TYPES:
            priority_samples.append(sample)

    print(f"  ✓ {len(priority_samples)}개 필터링 완료 (전체의 {len(priority_samples)/len(dataset)*100:.1f}%)")

    if args.sample_count:
        priority_samples = priority_samples[:args.sample_count]
        print(f"  (테스트용 샘플 제한: {len(priority_samples)}개)")

    if not priority_samples:
        print("  ✗ 해당 케이스가 없습니다. 종료.")
        sys.exit(1)

    # 3. PriorityDetector + AccidentTypeMapper 초기화
    print("\n[Step 3] 모델 초기화 중...")
    detector = PriorityDetector(model_name="yolov8n.pt", conf_threshold=0.35)
    print("  ✓ PriorityDetector (YOLOv8n) 준비 완료")

    mapper = AccidentTypeMapper(
        mapping_path=config["config_refs"]["mapping"],
        hierarchy_path=config["config_refs"]["hierarchy"],
    )
    print(f"  ✓ AccidentTypeMapper 준비 완료 ({mapper.total_types} 사고 유형)")

    # 4. 선/후진입 판단 및 사고 유형 예측
    print(f"\n[Step 4] 선/후진입 판단 및 사고 유형 예측 중... ({len(priority_samples)}개)")

    all_results = []
    priority_correct = 0
    type_correct = 0
    priority_attempted = 0

    for idx, sample in enumerate(priority_samples):
        if (idx + 1) % max(1, len(priority_samples) // 10) == 0:
            print(f"  [{idx + 1}/{len(priority_samples)}] 처리 중...")
            sys.stdout.flush()

        info = get_sample_info(sample)
        video_path = info.get("video_path", "")
        object_id = info.get("accident_object", -1)
        place_id = info.get("accident_place", -1)
        gt_type = info.get("accident_type")

        gt_priority = GT_PRIORITY_MAP.get(gt_type)  # GT 선/후진입

        try:
            # 선/후진입 판단
            priority_result = detector.detect_priority(video_path)
            predicted_priority = priority_result["priority"]

            # priority가 unknown이 아닌 경우만 정확도 계산
            if predicted_priority != "unknown" and gt_priority is not None:
                priority_attempted += 1
                if predicted_priority == gt_priority:
                    priority_correct += 1

            # 사고 유형 예측
            priority_input = predicted_priority if predicted_priority != "unknown" else None
            predicted_type, confidence = mapper.map_to_code(
                structured_info=None,
                object_id=object_id,
                place_id=place_id,
                priority=priority_input,
            )

            if predicted_type is not None and gt_type is not None:
                if int(predicted_type) == int(gt_type):
                    type_correct += 1

            all_results.append({
                "sample_id": info.get("video_name", "unknown"),
                "gt_type": gt_type,
                "gt_priority": gt_priority,
                "gt_object": object_id,
                "gt_place": place_id,
                "predicted_priority": predicted_priority,
                "priority_confidence": priority_result["confidence"],
                "a_entry_frame": priority_result["a_entry_frame"],
                "b_entry_frame": priority_result["b_entry_frame"],
                "predicted_type": predicted_type,
                "type_confidence": confidence,
                "type_correct": (
                    int(predicted_type) == int(gt_type)
                    if predicted_type is not None and gt_type is not None
                    else False
                ),
                "priority_correct": (
                    predicted_priority == gt_priority
                    if predicted_priority != "unknown" and gt_priority is not None
                    else None
                ),
            })

        except Exception as e:
            print(f"  경고: 샘플 {idx} 처리 실패 - {str(e)[:80]}")
            all_results.append({
                "sample_id": info.get("video_name", "unknown"),
                "gt_type": gt_type,
                "gt_priority": gt_priority,
                "error": str(e),
            })

    # 5. 평가
    print("\n[Step 5] 성능 평가 중...")
    total = len(all_results)
    valid = len([r for r in all_results if "error" not in r])

    priority_acc = priority_correct / priority_attempted if priority_attempted > 0 else 0.0
    type_acc = type_correct / valid if valid > 0 else 0.0

    eval_result = {
        "total_samples": total,
        "valid_samples": valid,
        "priority_attempted": priority_attempted,
        "priority_correct": priority_correct,
        "priority_accuracy": round(priority_acc, 4),
        "type_correct": type_correct,
        "type_accuracy": round(type_acc, 4),
        "random_baseline_priority": 0.5,
        "random_baseline_type": round(1 / len(PRIORITY_TYPES), 4),
    }

    print(f"  선/후진입 판단 정확도: {priority_acc:.4f} ({priority_correct}/{priority_attempted})")
    print(f"  사고 유형 분류 정확도: {type_acc:.4f} ({type_correct}/{valid})")
    print(f"  랜덤 baseline (priority): 0.5000")
    print(f"  랜덤 baseline (type):     {eval_result['random_baseline_type']:.4f}")

    # 6. 결과 저장
    print("\n[Step 6] 결과 저장 중...")
    output_file = output_dir / "phase3_output.json"
    eval_file = output_dir / "phase3_eval.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"  ✓ {output_file}")

    with open(eval_file, "w", encoding="utf-8") as f:
        json.dump(eval_result, f, ensure_ascii=False, indent=2)
    print(f"  ✓ {eval_file}")

    print("\n" + "=" * 70)
    print("Phase 3 완료!")
    print("=" * 70)


if __name__ == "__main__":
    main()
