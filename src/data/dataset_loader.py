"""
AIHUB 교통사고 영상 데이터셋 로더

구조:
- 영상: {data_root}/{split}/영상_extracted/*.mp4
- 영상 라벨: {data_root}/{split}/라벨_extracted/*.json
- 이미지 라벨: {data_root}/{split}/이미지라벨_extracted_correct/{video_name}/*.json
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class AccidentSample:
    """단일 사고 영상 샘플"""
    video_name: str
    video_path: str
    video_label: Dict
    image_labels: List[Dict]
    negligence_rate_a: int
    negligence_rate_b: int


def load_dataset(
    data_root: str,
    split: str = "Training",
    exclude_list: Optional[str] = None
) -> List[AccidentSample]:
    """
    AIHUB 데이터셋 로드

    Args:
        data_root: 데이터셋 루트 경로
        split: "Training" 또는 "Validation"
        exclude_list: 제외할 샘플 ID 목록 JSON 파일 경로

    Returns:
        AccidentSample 리스트
    """

    # 제외 목록 로드
    excluded_videos = set()
    if exclude_list and os.path.exists(exclude_list):
        with open(exclude_list, 'r') as f:
            exclude_data = json.load(f)
            excluded_videos = set(exclude_data.get("excluded_samples", []))

    # 경로 구성 (split: "Training" → "1.Training", "Validation" → "2.Validation")
    split_num = {"Training": "1.Training", "Validation": "2.Validation"}.get(split, split)
    split_root = Path(data_root) / split_num
    video_dir = split_root / "영상_extracted"
    video_label_dir = split_root / "라벨_extracted"
    image_label_dir = split_root / "이미지라벨_extracted_correct"

    # 각 경로 존재 확인
    if not video_dir.exists():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")
    if not video_label_dir.exists():
        raise FileNotFoundError(f"Video label directory not found: {video_label_dir}")
    if not image_label_dir.exists():
        raise FileNotFoundError(f"Image label directory not found: {image_label_dir}")

    # 영상 파일 목록
    video_files = sorted(video_dir.glob("*.mp4"))
    print(f"Found {len(video_files)} video files", flush=True)

    samples = []

    for idx, video_path in enumerate(video_files):
        if (idx + 1) % 1000 == 0:
            print(f"  Processing {idx + 1}/{len(video_files)}...", flush=True)
        video_name = video_path.stem  # 확장자 제거

        # 제외 샘플 스킵
        if video_name in excluded_videos:
            continue

        # 영상 라벨 로드
        video_label_path = video_label_dir / f"{video_name}.json"
        if not video_label_path.exists():
            print(f"WARNING: Video label not found for {video_name}")
            continue

        with open(video_label_path, 'r', encoding='utf-8') as f:
            video_label = json.load(f)

        # 이미지 라벨 로드 (프레임 순 정렬)
        image_label_subdir = image_label_dir / video_name
        image_labels = []

        if image_label_subdir.exists():
            image_label_files = sorted(image_label_subdir.glob("*.json"))
            for img_label_path in image_label_files:
                with open(img_label_path, 'r', encoding='utf-8') as f:
                    image_labels.append(json.load(f))

        # 과실비율 추출
        negligence_rate_a = video_label.get("video", {}).get("accident_negligence_rateA", 0)
        negligence_rate_b = video_label.get("video", {}).get("accident_negligence_rateB", 100)

        sample = AccidentSample(
            video_name=video_name,
            video_path=str(video_path),
            video_label=video_label,
            image_labels=image_labels,
            negligence_rate_a=negligence_rate_a,
            negligence_rate_b=negligence_rate_b
        )

        samples.append(sample)

    return samples


def get_sample_info(sample: AccidentSample) -> Dict:
    """샘플 메타데이터 추출"""
    video_info = sample.video_label.get("video", {})

    return {
        "video_name": sample.video_name,
        "accident_type": video_info.get("traffic_accident_type"),
        "accident_object": video_info.get("accident_object"),
        "accident_place": video_info.get("accident_place"),
        "negligence_rate_a": sample.negligence_rate_a,
        "negligence_rate_b": sample.negligence_rate_b,
        "num_frames": len(sample.image_labels),
        "video_path": sample.video_path
    }


if __name__ == "__main__":
    # 테스트 코드
    data_root = "/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터"
    exclude_list = "/data/cyclamen/repos/car-accident-analysis/config/exclude_samples.json"

    print("Loading dataset...")
    samples = load_dataset(data_root, split="Training", exclude_list=exclude_list)
    print(f"Loaded {len(samples)} samples")

    # 첫 3개 샘플 정보 출력
    for i, sample in enumerate(samples[:3]):
        info = get_sample_info(sample)
        print(f"\nSample {i}: {info}")
