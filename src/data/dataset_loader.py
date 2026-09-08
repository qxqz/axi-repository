"""
AIHUB 교통사고 영상 데이터셋 로더

구조:
- 영상: {data_root}/{split}/영상_extracted/*.mp4
- 영상 라벨: {data_root}/{split}/라벨_extracted/*.json
- 이미지 라벨: {data_root}/{split}/이미지라벨_extracted_correct/{video_name}/*.json
"""

import hashlib
import json
import os
import pickle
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


def _get_cache_path(
    data_root: str,
    split: str,
    exclude_list: Optional[str],
) -> Path:
    """캐시 파일 경로를 반환한다.

    캐시 키: data_root + split + exclude_list 경로를 MD5 해시한 값.
    캐시 위치: /local_datasets/{user}/202609/ (worker node 로컬 디스크).
    헤드 노드에서 접근 불가한 경우 /tmp/ 로 폴백한다.

    Args:
        data_root: 데이터셋 루트 경로.
        split: 데이터 분할 이름.
        exclude_list: 제외 목록 파일 경로 (없으면 빈 문자열).

    Returns:
        캐시 파일 경로 (Path 객체).
    """
    key = f"{data_root}|{split}|{exclude_list or ''}"
    key_hash = hashlib.md5(key.encode()).hexdigest()[:8]
    cache_filename = f"dataset_cache_{split}_{key_hash}.pkl"

    user = os.environ.get("USER", "cyclamen")
    local_cache_dir = Path(f"/local_datasets/{user}/202609")
    if local_cache_dir.exists():
        return local_cache_dir / cache_filename
    return Path("/tmp") / cache_filename


def load_dataset(
    data_root: str,
    split: str = "Training",
    exclude_list: Optional[str] = None,
    cache: bool = True,
) -> List[AccidentSample]:
    """AIHUB 데이터셋 로드.

    동일한 인자로 재실행 시 로컬 디스크 pickle 캐시를 사용해 빠르게 로드한다.
    캐시가 없거나 cache=False이면 원본 JSON에서 전체 로드 후 캐시를 저장한다.

    Args:
        data_root: 데이터셋 루트 경로.
        split: "Training" 또는 "Validation".
        exclude_list: 제외할 샘플 ID 목록 JSON 파일 경로.
        cache: True이면 캐시 사용 (기본값). False이면 항상 원본에서 로드.

    Returns:
        AccidentSample 리스트.
    """
    cache_path = _get_cache_path(data_root, split, exclude_list)

    # 캐시 히트
    if cache and cache_path.exists():
        print(f"  [캐시] {cache_path} 에서 로드 중...", flush=True)
        with open(cache_path, "rb") as f:
            samples = pickle.load(f)
        print(f"  [캐시] ✓ {len(samples)} 샘플 로드 완료 (캐시 사용)", flush=True)
        return samples

    # 캐시 미스 → 원본 로드
    if cache:
        print(f"  [캐시] 미스 → 원본 JSON에서 로드 후 캐시 저장 예정", flush=True)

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

    # 캐시 저장
    if cache:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "wb") as f:
                pickle.dump(samples, f)
            print(f"  [캐시] ✓ {cache_path} 에 저장 완료", flush=True)
        except Exception as e:
            print(f"  [캐시] 저장 실패 (무시): {e}", flush=True)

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
