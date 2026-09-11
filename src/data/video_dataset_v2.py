"""Phase 7용 PyTorch Dataset.

SlowFast 백본에 맞게 Slow/Fast 두 스트림 프레임을 반환한다.
계층적 레이블: (group_id, feature_id, a_progress_id, b_progress_id)

SlowFast 프레임 샘플링 전략:
    - Slow: T_slow 프레임, 고해상도 (224×224) — 외관 정보
    - Fast: T_fast 프레임, 저해상도 (96×96) — 모션 정보
    - T_fast = T_slow * alpha (alpha=4, 논문 기본값)
"""

import logging
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# ImageNet 정규화 상수
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_VALID_FILMING_WAY = "bb"
_VALID_POV = 1


def filter_valid_samples_v2(
    samples,
    hierarchy_index: Dict,
) -> List[Dict]:
    """Phase 7용 유효 샘플 필터링.

    Phase 6과 동일한 bb+pov=1 필터링에 추가로
    feature_id, a_progress_id, b_progress_id GT 레이블을 계산한다.

    Args:
        samples: AccidentSample 리스트.
        hierarchy_index: build_hierarchy_index() 반환값.

    Returns:
        각 요소:
        {
            "sample": AccidentSample,
            "group_id": int,
            "feature_id": int,
            "a_progress_id": int,
            "b_progress_id": int,
            "negligence_a": int,
            "negligence_b": int,
        }
    """
    object_to_id = hierarchy_index["object_to_id"]
    place_to_id = hierarchy_index["place_to_id"]
    feature_to_id = hierarchy_index["feature_to_id"]
    a_progress_to_id = hierarchy_index["a_progress_to_id"]
    b_progress_to_id = hierarchy_index["b_progress_to_id"]
    raw_gid_to_group_id = hierarchy_index["raw_gid_to_group_id"]
    leaf_to_negligence = hierarchy_index["leaf_to_negligence"]

    # mapping id → name 역매핑 (object, place, feature)
    id_to_object = {v: k for k, v in object_to_id.items()}
    id_to_place = {v: k for k, v in place_to_id.items()}
    id_to_feature = {v: k for k, v in feature_to_id.items()}
    id_to_a = {v: k for k, v in a_progress_to_id.items()}
    id_to_b = {v: k for k, v in b_progress_to_id.items()}

    valid = []
    skip_filter = skip_group = skip_feature = skip_progress = 0

    for sample in samples:
        video_info = sample.video_label.get("video", {})

        # filming_way / pov 필터
        if video_info.get("filming_way") != _VALID_FILMING_WAY:
            skip_filter += 1
            continue
        if int(video_info.get("video_point_of_view", 0)) != _VALID_POV:
            skip_filter += 1
            continue

        # isObjectA/B 존재 확인 (촬영자 시점 결정)
        ego_is_a = _determine_ego(sample)
        if ego_is_a is None:
            skip_filter += 1
            continue

        # GT object_id, place_id
        try:
            obj_id_raw = int(video_info.get("accident_object", -1))
            place_id_raw = int(video_info.get("accident_place", -1))
        except (ValueError, TypeError):
            skip_group += 1
            continue

        if obj_id_raw < 0 or place_id_raw < 0:
            skip_group += 1
            continue

        raw_gid = obj_id_raw * 15 + place_id_raw
        group_id = raw_gid_to_group_id.get(raw_gid)
        if group_id is None:
            skip_group += 1
            continue

        # GT feature_id: accident_feature 필드
        try:
            feat_id_raw = int(video_info.get("accident_feature", -1))
        except (ValueError, TypeError):
            skip_feature += 1
            continue

        if feat_id_raw < 0 or feat_id_raw not in {
            v for v in feature_to_id.values()
        }:
            skip_feature += 1
            continue
        feature_id = feat_id_raw

        # GT a_progress_id, b_progress_id: progress 필드
        a_prog_raw = video_info.get("a_progress")
        b_prog_raw = video_info.get("b_progress")
        if a_prog_raw is None or b_prog_raw is None:
            skip_progress += 1
            continue

        try:
            a_id = int(a_prog_raw)
            b_id = int(b_prog_raw)
        except (ValueError, TypeError):
            skip_progress += 1
            continue

        negligence = leaf_to_negligence.get((feature_id, a_id, b_id))
        if negligence is None:
            skip_progress += 1
            continue

        valid.append({
            "sample": sample,
            "ego_is_a": ego_is_a,
            "group_id": group_id,
            "feature_id": feature_id,
            "a_progress_id": a_id,
            "b_progress_id": b_id,
            "negligence_a": negligence[0],
            "negligence_b": negligence[1],
        })

    logger.info(
        f"필터링: 전체 {len(samples)} → 유효 {len(valid)} "
        f"(필터 {skip_filter}, 그룹없음 {skip_group}, "
        f"feature없음 {skip_feature}, progress없음 {skip_progress})"
    )
    return valid


def _determine_ego(sample) -> Optional[bool]:
    """촬영자가 A인지 B인지 판별한다."""
    for img_label in sample.image_labels:
        for obj in img_label.get("objects", []):
            if obj.get("isObjectB", False):
                return True
            if obj.get("isObjectA", False):
                return False
    return None


def _sample_frame_indices(total_frames: int, n: int, late_bias: float) -> List[int]:
    """후반부 편향 프레임 인덱스 샘플링.

    Args:
        total_frames: 전체 프레임 수.
        n: 샘플링할 프레임 수.
        late_bias: 후반부 비율 (0.6~0.8 권장).

    Returns:
        정렬된 프레임 인덱스 리스트.
    """
    if total_frames <= n:
        return list(range(total_frames))

    n_late = int(n * late_bias)
    n_early = n - n_late
    mid = total_frames // 2

    early_idxs = np.linspace(0, mid - 1, n_early, dtype=int).tolist()
    late_idxs = np.linspace(mid, total_frames - 1, n_late, dtype=int).tolist()
    return sorted(set(early_idxs + late_idxs))


def _read_frames(
    video_path: str,
    indices: List[int],
    size: int,
    augment: bool = False,
) -> np.ndarray:
    """지정된 인덱스의 프레임을 읽어 정규화한다.

    Args:
        video_path: 영상 경로.
        indices: 읽을 프레임 인덱스 리스트.
        size: 출력 해상도 (정사각형).
        augment: 학습용 augmentation 적용 여부.

    Returns:
        (n, size, size, 3) float32 배열 (ImageNet 정규화).
    """
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    idx_set = set(indices)
    frame_idx = 0

    while cap.isOpened() and len(frames) < len(indices):
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in idx_set:
            frame = cv2.resize(frame, (size, size))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = frame.astype(np.float32) / 255.0
            if augment:
                frame = _augment_frame(frame)
            frame = (frame - _MEAN) / _STD
            frames.append(frame)
        frame_idx += 1
    cap.release()

    if not frames:
        return np.zeros((len(indices), size, size, 3), dtype=np.float32)

    # 부족한 프레임 패딩
    while len(frames) < len(indices):
        frames.append(frames[-1])

    return np.stack(frames, axis=0)


def _augment_frame(frame: np.ndarray) -> np.ndarray:
    """학습용 augmentation."""
    # Brightness
    if np.random.rand() < 0.5:
        frame = np.clip(frame * np.random.uniform(0.8, 1.2), 0.0, 1.0)
    # Contrast
    if np.random.rand() < 0.5:
        mean = frame.mean()
        frame = np.clip((frame - mean) * np.random.uniform(0.8, 1.2) + mean,
                        0.0, 1.0)
    # Horizontal flip (낮은 확률 유지)
    if np.random.rand() < 0.2:
        frame = frame[:, ::-1, :].copy()
    return frame


class VideoHierarchicalDataset(Dataset):
    """SlowFast + 계층적 헤드용 데이터셋.

    __getitem__ 반환:
        (slow_frames, fast_frames, group_id, feature_id, a_progress_id,
         b_progress_id, negligence_a, negligence_b)

        slow_frames: (T_slow, 3, H_slow, W_slow) float32 텐서
        fast_frames: (T_fast, 3, H_fast, W_fast) float32 텐서
    """

    def __init__(
        self,
        items: List[Dict],
        t_slow: int = 8,
        t_fast: int = 32,
        slow_size: int = 224,
        fast_size: int = 96,
        late_bias: float = 0.7,
        augment: bool = False,
    ) -> None:
        """VideoHierarchicalDataset 초기화.

        Args:
            items: filter_valid_samples_v2() 반환 리스트.
            t_slow: Slow pathway 프레임 수 (논문 기본값 8).
            t_fast: Fast pathway 프레임 수 (논문 기본값 32, α=4).
            slow_size: Slow 해상도.
            fast_size: Fast 해상도 (작을수록 모션 특징 강조).
            late_bias: 후반부 편향 비율.
            augment: 학습용 augmentation 적용 여부.
        """
        self.items = items
        self.t_slow = t_slow
        self.t_fast = t_fast
        self.slow_size = slow_size
        self.fast_size = fast_size
        self.late_bias = late_bias
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple:
        item = self.items[idx]
        video_path = str(item["sample"].video_path)

        # 전체 프레임 수 확인
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        total_frames = max(total_frames, 1)

        # Slow/Fast 인덱스 샘플링
        slow_indices = _sample_frame_indices(total_frames, self.t_slow, self.late_bias)
        fast_indices = _sample_frame_indices(total_frames, self.t_fast, self.late_bias)

        # 프레임 읽기
        slow_arr = _read_frames(video_path, slow_indices, self.slow_size, self.augment)
        fast_arr = _read_frames(video_path, fast_indices, self.fast_size, self.augment)

        # (T, H, W, 3) → (T, 3, H, W)
        slow_t = torch.from_numpy(slow_arr).permute(0, 3, 1, 2).float()
        fast_t = torch.from_numpy(fast_arr).permute(0, 3, 1, 2).float()

        return (
            slow_t,
            fast_t,
            item["group_id"],
            item["feature_id"],
            item["a_progress_id"],
            item["b_progress_id"],
            item["negligence_a"],
            item["negligence_b"],
        )


def compute_sample_weights_v2(items: List[Dict]) -> List[float]:
    """WeightedRandomSampler용 가중치 계산.

    (group_id, feature_id) 조합 빈도 기반.
    """
    counts: Counter = Counter(
        (item["group_id"], item["feature_id"]) for item in items
    )
    return [
        1.0 / counts[(item["group_id"], item["feature_id"])]
        for item in items
    ]
