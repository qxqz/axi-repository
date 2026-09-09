"""Phase 2: iFinder 스타일 구조화 JSON 추출 및 사고 유형 분류.

전체 AIHUB 데이터셋에 대해 zero-shot 구조화 JSON 추출을 수행하고,
사고 유형별 분류 성능을 평가한다.

프로세스:
    1. AIHUB 데이터셋 로드 (17,645개)
    2. Qwen2.5-VL-7B + iFinderExtractor 초기화
    3. 각 샘플의 영상에서 키프레임 추출 (5프레임)
    4. VLM으로 구조화 JSON 추출
    5. AccidentTypeMapper로 사고 유형 코드 예측
    6. GT와 비교 → per-class F1 계산
    7. 결과 저장 (ifinder_output.json, ifinder_eval.json)

사용법:
    python phase2_ifinder_extraction.py \
        --config configs/base.yaml \
        --sample-count 100 \
        --n-frames 5
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

sys.path.insert(0, str(Path(__file__).parent))

from data.dataset_loader import get_sample_info, load_dataset
from models import (
    AccidentDescriptionGenerator,
    LLMConfig,
)
from models.frame_extractor import encode_frame_base64, extract_keyframes
from models.ifinder_extractor import iFinderExtractor
from models.qwen_vlm_client import QwenVLMClient
from models.type_mapper import AccidentTypeMapper, evaluate_predictions


def load_config(config_path: str) -> dict:
    """YAML 설정 파일 로드.

    Args:
        config_path: YAML 파일 경로.

    Returns:
        파싱된 설정 딕셔너리.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    """Phase 2 메인 실행 함수."""
    parser = argparse.ArgumentParser(
        description="Phase 2: iFinder Structured JSON Extraction"
    )
    parser.add_argument(
        "--config", type=str, default="configs/base.yaml", help="설정 파일 경로"
    )
    parser.add_argument(
        "--sample-count", type=int, default=None, help="처리할 샘플 개수 (테스트용)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None, help="출력 디렉토리 (기본: outputs/)"
    )
    parser.add_argument(
        "--n-frames", type=int, default=5, help="추출할 키프레임 개수"
    )

    args = parser.parse_args()

    # 설정 로드
    config = load_config(args.config)
    dataset_config = config["dataset"]
    output_config = config["output"]

    output_dir = args.output_dir or output_config["backup"]
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("Phase 2: iFinder Structured JSON Extraction & Accident Type Classification")
    print("=" * 70)

    # 1. 데이터셋 로드
    print("\n[Step 1] AIHUB 데이터셋 로드 중...")
    print(f"  경로: {dataset_config['root']}")
    print(f"  분할: {dataset_config['split']}")
    sys.stdout.flush()

    dataset = load_dataset(
        dataset_config["root"],
        split=dataset_config["split"],
        exclude_list=dataset_config.get("exclude_list"),
    )
    print(f"  ✓ {len(dataset)} 샘플 로드 완료")
    sys.stdout.flush()

    if args.sample_count:
        dataset = dataset[: args.sample_count]
        print(f"  (테스트용 샘플 개수 제한: {len(dataset)}개)")

    # 2. VLM 클라이언트 초기화
    print("\n[Step 2] VLM 클라이언트 초기화 중...")
    try:
        vlm_client = QwenVLMClient(model_name="Qwen/Qwen2.5-VL-7B-Instruct")
        print(f"  ✓ Qwen2.5-VL-7B 로드 완료")
    except Exception as e:
        print(f"  ✗ VLM 초기화 실패: {e}")
        sys.exit(1)
    sys.stdout.flush()

    # 3. iFinder 및 TypeMapper 초기화
    print("\n[Step 3] iFinder & TypeMapper 초기화 중...")
    mapping_path = config["config_refs"]["mapping"]
    hierarchy_path = config["config_refs"]["hierarchy"]

    extractor = iFinderExtractor(
        vlm_client=vlm_client,
        mapping_path=mapping_path,
        max_retries=3,
    )
    print(f"  ✓ iFinderExtractor 준비 완료")

    mapper = AccidentTypeMapper(
        mapping_path=mapping_path,
        hierarchy_path=hierarchy_path,
        training_dataset=dataset,
    )
    print(f"  ✓ AccidentTypeMapper 준비 완료 ({mapper.total_types} 사고 유형)")
    sys.stdout.flush()

    # 4. 구조화 JSON 추출 및 분류
    print("\n[Step 4] 구조화 JSON 추출 및 사고 유형 분류 중...")
    print(f"  샘플 수: {len(dataset)}")
    print(f"  키프레임: {args.n_frames}개/샘플")

    all_predictions = []
    parse_success_count = 0
    skipped_count = 0
    debug_logged = False  # 첫 파싱 실패 응답 로그 1회만 출력

    for idx, sample in enumerate(dataset):
        if (idx + 1) % max(1, len(dataset) // 10) == 0:
            print(f"  [{idx + 1}/{len(dataset)}] 처리 중...")
            sys.stdout.flush()

        try:
            info = get_sample_info(sample)
            video_path = info.get("video_path")
            object_id = info.get("accident_object", -1)
            place_id = info.get("accident_place", -1)
            gt_type = info.get("accident_type") or info.get("traffic_accident_type")

            # 유효성 검사
            if not video_path or object_id == -1 or place_id == -1:
                skipped_count += 1
                continue

            # 키프레임 추출
            frames = extract_keyframes(video_path, n_frames=args.n_frames)
            if not frames:
                skipped_count += 1
                continue

            # Base64 인코딩
            frames_b64 = [encode_frame_base64(f) for f in frames]
            if not frames_b64:
                skipped_count += 1
                continue

            # 구조화 JSON 추출
            extraction_result = extractor.extract(
                frames_b64=frames_b64,
                sample_metadata={"accident_object": object_id, "accident_place": place_id},
            )

            if extraction_result["parse_success"]:
                parse_success_count += 1
                structured_info = extraction_result["structured_info"]
            else:
                structured_info = None
                # 첫 파싱 실패 시 raw response 디버그 출력
                if not debug_logged:
                    raw_err = extraction_result.get("error", "")
                    print(f"\n  [DEBUG] 첫 파싱 실패 샘플 idx={idx}")
                    print(f"  [DEBUG] 오류: {raw_err}")
                    debug_logged = True

            # 사고 유형 예측
            predicted_code, confidence = mapper.map_to_code(
                structured_info=structured_info,
                object_id=object_id,
                place_id=place_id,
            )

            # 결과 저장
            all_predictions.append(
                {
                    "sample_id": info.get("video_name", "unknown"),
                    "gt_accident_type": gt_type,
                    "gt_object": object_id,
                    "gt_place": place_id,
                    "frames_analyzed": len(frames_b64),
                    "structured_info": structured_info,
                    "predicted_code": predicted_code,
                    "confidence": confidence,
                    "parse_success": extraction_result["parse_success"],
                    "parse_error": extraction_result.get("error"),
                }
            )

        except Exception as e:
            skipped_count += 1
            if (idx + 1) % 100 == 0:
                print(f"    경고: 샘플 {idx} 처리 실패 - {str(e)[:50]}")
            sys.stdout.flush()

    print(
        f"  ✓ 추출 완료 (성공: {len(all_predictions)}, 스킵: {skipped_count}, "
        f"파싱 성공률: {parse_success_count}/{len(all_predictions)})"
    )
    sys.stdout.flush()

    # 5. 성능 평가
    print("\n[Step 5] 성능 평가 중...")
    # all_predictions에는 이미 gt_accident_type이 포함되어 있으므로
    # dataset(원본 인덱스)과 별도로 평가 함수에 GT를 직접 전달
    eval_result = evaluate_predictions(predictions=all_predictions)

    print(f"  Overall Accuracy: {eval_result['overall_accuracy']:.4f}")
    print(f"  Parse Success Rate: {eval_result['parse_success_rate']:.4f}")
    print(f"  Zero-shot F1: {eval_result.get('zero_shot_f1', 0.0):.4f}")
    print(f"  Total Predictions: {eval_result['total']}")

    # 상위 10개 코드별 F1
    top_f1s = sorted(
        eval_result.get("per_class_f1", {}).items(),
        key=lambda x: x[1],
        reverse=True,
    )[:10]
    if top_f1s:
        print(f"\n  Top 10 Classes (F1):")
        for code, f1 in top_f1s:
            support = eval_result.get("per_class_support", {}).get(code, 0)
            print(f"    {code}: F1={f1:.4f}, Support={support}")

    sys.stdout.flush()

    # 6. 결과 저장
    print("\n[Step 6] 결과 저장 중...")

    # ifinder_output.json
    output_file = os.path.join(output_dir, "ifinder_output.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, ensure_ascii=False, indent=2)
    print(f"  ✓ {output_file}")

    # ifinder_eval.json
    eval_file = os.path.join(output_dir, "ifinder_eval.json")
    with open(eval_file, "w", encoding="utf-8") as f:
        json.dump(eval_result, f, ensure_ascii=False, indent=2)
    print(f"  ✓ {eval_file}")

    print("\n" + "=" * 70)
    print("Phase 2 완료!")
    print("=" * 70)
    print(f"\n다음 단계: 성능이 낮은 사고 유형 분석 및 프롬프트 튜닝")
    print(f"  분석 파일: {eval_file}")
    print(f"  상세 결과: {output_file}")


if __name__ == "__main__":
    main()
