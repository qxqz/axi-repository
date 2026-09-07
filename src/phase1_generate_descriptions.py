"""Phase 1: Temperature Sampling으로 다양한 사고 설명문 생성.

프로세스:
    1. AIHUB 데이터셋 로드
    2. 각 샘플의 (object, place, feature) 조합 추출
    3. LLM(Claude/OpenAI)로 reason/avoidance 설명문 생성 (여러 temperature)
    4. 생성된 설명문 저장
    5. 분류 LLM 파인튜닝용 데이터셋 구성

사용법:
    python phase1_generate_descriptions.py \
        --config configs/base.yaml \
        --use-mock \
        --sample-count 100
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import yaml

sys.path.insert(0, str(Path(__file__).parent))

from data.dataset_loader import get_sample_info, load_dataset
from models import (
    AccidentDescriptionGenerator,
    DescriptionDatasetBuilder,
    LLMConfig,
    MockLLMClient,
    UniversalLLMClient,
)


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
    """Phase 1 메인 실행 함수."""
    parser = argparse.ArgumentParser(
        description="Phase 1: Temperature Sampling Description Generator"
    )
    parser.add_argument(
        "--config", type=str, default="configs/base.yaml", help="설정 파일 경로"
    )
    parser.add_argument(
        "--use-mock", action="store_true", help="모킹 LLM 사용 (테스트용)"
    )
    parser.add_argument(
        "--llm-provider",
        type=str,
        default="claude",
        choices=["claude", "openai"],
        help="LLM 제공자",
    )
    parser.add_argument(
        "--sample-count", type=int, default=None, help="처리할 샘플 개수 (테스트용)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None, help="출력 디렉토리 (기본: outputs/)"
    )

    args = parser.parse_args()

    # 설정 로드
    config = load_config(args.config)
    dataset_config = config["dataset"]
    output_config = config["output"]

    output_dir = args.output_dir or output_config["backup"]
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("Phase 1: Temperature Sampling Description Generator")
    print("=" * 60)

    # 1. 데이터셋 로드
    print("\n[Step 1] AIHUB 데이터셋 로드 중...")
    print(f"  경로: {dataset_config['root']}")
    print(f"  분할: {dataset_config['split']}")
    sys.stdout.flush()

    dataset = load_dataset(
        dataset_config["root"],
        split=dataset_config["split"],
        exclude_list=dataset_config.get("exclude_list")
    )
    print(f"  ✓ {len(dataset)} 샘플 로드 완료")
    sys.stdout.flush()

    if args.sample_count:
        dataset = dataset[:args.sample_count]
        print(f"  (테스트용 샘플 개수 제한: {len(dataset)}개)")

    # 2. Description Generator 초기화
    print("\n[Step 2] Description Generator 초기화 중...")
    mapping_path = config["config_refs"]["mapping"]
    hierarchy_path = config["config_refs"]["hierarchy"]
    print(f"  Mapping: {mapping_path}")
    print(f"  Hierarchy: {hierarchy_path}")
    sys.stdout.flush()

    generator = AccidentDescriptionGenerator(mapping_path, hierarchy_path)
    print(f"  ✓ Generator 준비 완료")
    sys.stdout.flush()

    # 3. LLM 클라이언트 초기화
    print("\n[Step 3] LLM 클라이언트 초기화 중...")
    if args.use_mock:
        llm_client = MockLLMClient()
        print(f"  ✓ MockLLMClient 사용 (테스트 모드)")
    else:
        llm_config = LLMConfig(
            provider=args.llm_provider,
            model="claude-3-5-sonnet-20241022" if args.llm_provider == "claude" else "gpt-4o-mini"
        )
        try:
            llm_client = UniversalLLMClient(llm_config)
            print(f"  ✓ {args.llm_provider.upper()} 클라이언트 준비 완료")
        except ValueError as e:
            print(f"  ✗ LLM 클라이언트 초기화 실패: {e}")
            print(f"    환경변수 설정: ANTHROPIC_API_KEY 또는 OPENAI_API_KEY")
            sys.exit(1)

    # 4. 설명문 생성
    print("\n[Step 4] 설명문 생성 중...")
    print(f"  샘플 수: {len(dataset)}")
    print(f"  온도(Temperature): [0.3, 0.5, 0.7, 0.9]")
    print(f"  Description 종류: reason + avoidance = 8개/샘플")

    builder = DescriptionDatasetBuilder(generator)
    processed_count = 0
    skipped_count = 0

    for idx, sample in enumerate(dataset):
        if (idx + 1) % max(1, len(dataset) // 10) == 0:
            print(f"  [{idx + 1}/{len(dataset)}] 처리 중...")

        try:
            info = get_sample_info(sample)
            object_id = info["accident_object"]
            place_id = info["accident_place"]
            feature_id = info.get("accident_type", -1)  # 보충: traffic_accident_type 필드명 확인 필요

            # 유효성 검사
            if object_id == -1 or place_id == -1:
                skipped_count += 1
                continue

            builder.add_sample(
                sample_id=info["video_name"],
                object_id=object_id,
                place_id=place_id,
                feature_id=feature_id,
                negligence_rate_a=info["negligence_rate_a"],
                negligence_rate_b=info["negligence_rate_b"]
            )
            processed_count += 1

        except Exception as e:
            skipped_count += 1
            if (idx + 1) % 100 == 0:
                print(f"    경고: 샘플 {idx} 처리 실패 - {str(e)[:50]}")

    print(f"  ✓ 프롬프트 생성 완료 (성공: {processed_count}, 스킵: {skipped_count})")

    # 5. LLM API 호출 및 설명문 생성
    print("\n[Step 5] LLM으로 설명문 생성 중...")
    all_descriptions = builder.descriptions
    generated_descriptions = []

    for batch_idx, sample_data in enumerate(all_descriptions):
        if (batch_idx + 1) % max(1, len(all_descriptions) // 10) == 0:
            print(f"  [{batch_idx + 1}/{len(all_descriptions)}] 생성 중...")

        reason_prompts = sample_data["reason_prompts"]
        avoidance_prompts = sample_data["avoidance_prompts"]

        # Reason 생성
        reason_results = llm_client.generate_batch(reason_prompts)
        # Avoidance 생성
        avoidance_results = llm_client.generate_batch(avoidance_prompts)

        generated_descriptions.append({
            "sample_id": sample_data["sample_id"],
            "object_id": sample_data["object_id"],
            "place_id": sample_data["place_id"],
            "feature_id": sample_data["feature_id"],
            "negligence_rate_a": sample_data["negligence_rate_a"],
            "negligence_rate_b": sample_data["negligence_rate_b"],
            "reasons": [
                {
                    "temperature": r["temperature"],
                    "text": r["generated_text"],
                    "success": r["success"]
                }
                for r in reason_results
            ],
            "avoidances": [
                {
                    "temperature": a["temperature"],
                    "text": a["generated_text"],
                    "success": a["success"]
                }
                for a in avoidance_results
            ]
        })

    print(f"  ✓ {len(generated_descriptions)}개 샘플의 설명문 생성 완료")

    # 6. 결과 저장
    print("\n[Step 6] 결과 저장 중...")
    output_file = os.path.join(output_dir, "phase1_generated_descriptions.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(generated_descriptions, f, ensure_ascii=False, indent=2)
    print(f"  ✓ {output_file}")

    # 7. 통계
    summary = builder.get_summary()
    summary_file = os.path.join(output_dir, "phase1_summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump({
            "total_samples": len(generated_descriptions),
            "descriptions_per_sample": 8,
            "temperatures": [0.3, 0.5, 0.7, 0.9],
            "description_types": ["reason", "avoidance"],
            "total_descriptions": len(generated_descriptions) * 8
        }, f, indent=2)
    print(f"  ✓ {summary_file}")

    print("\n" + "=" * 60)
    print("Phase 1 완료!")
    print("=" * 60)
    print(f"\n다음 단계: Phase 2 (분류 LLM 파인튜닝)")
    print(f"  입력: {output_file}")
    print(f"  작업: 생성된 description으로 분류 LLM 파인튜닝")


if __name__ == "__main__":
    main()
