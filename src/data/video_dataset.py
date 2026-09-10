"""영상 기반 Leaf 분류 모델용 PyTorch Dataset.

AccidentSample 리스트를 받아 (frames_tensor, group_id, local_leaf_idx) 형태로 변환한다.
Leaf 인덱스 매핑 테이블은 ProgressMatcher.leaves 기준으로 구성한다.

매핑 구조:
    group_id = object_id * 15 + place_id  (최대 60, 실제 존재하는 그룹만 유효)
    local_leaf_idx: 해당 그룹 내 leaf 순서 (0부터 시작)
    global_leaf_idx: ProgressMatcher.leaves 리스트 내 인덱스
"""

import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.models.frame_extractor import extract_keyframes

logger = logging.getLogger(__name__)

# Phase 5와 동일한 필터링 조건
_VALID_FILMING_WAY = "bb"
_VALID_POV = 1


def build_leaf_index(leaves: List[Dict]) -> Dict:
    """ProgressMatcher.leaves 리스트에서 leaf 인덱스 매핑 테이블을 구성한다.

    Args:
        leaves: ProgressMatcher._parse_leaves() 반환 리스트.
            각 요소: {"object": str, "place": str, "negligence_A": int, ...}

    Returns:
        {
            "group_to_leaves": Dict[int, List[int]],
                group_id → global_leaf_idx 리스트 (순서 고정)
            "global_to_local": Dict[int, Tuple[int, int]],
                global_leaf_idx → (group_id, local_leaf_idx)
            "local_to_global": Dict[int, Dict[int, int]],
                group_id → {local_leaf_idx: global_leaf_idx}
            "object_place_to_group": Dict[Tuple[int,int], int],
                (object_id, place_id) → group_id
            "group_to_object_place": Dict[int, Tuple[int,int]],
                group_id → (object_id, place_id)
            "max_leaves_per_group": int,
                그룹당 최대 leaf 수
            "num_groups": int,
                실제 존재하는 그룹 수
        }
    """
    from src.models.progress_matcher import ProgressMatcher

    # object_name/place_name → id 역매핑 (mapping.json에서)
    # ProgressMatcher를 통해 mapping 로드 시 자동 구성
    # 여기서는 leaves의 object/place 이름으로 group을 구성
    group_to_leaves: Dict[int, List[int]] = defaultdict(list)
    op_to_group: Dict[Tuple[str, str], int] = {}
    group_counter = 0

    for global_idx, leaf in enumerate(leaves):
        key = (leaf["object"], leaf["place"])
        if key not in op_to_group:
            op_to_group[key] = group_counter
            group_counter += 1
        gid = op_to_group[key]
        group_to_leaves[gid].append(global_idx)

    global_to_local: Dict[int, Tuple[int, int]] = {}
    local_to_global: Dict[int, Dict[int, int]] = defaultdict(dict)

    for gid, global_idxs in group_to_leaves.items():
        for local_idx, global_idx in enumerate(global_idxs):
            global_to_local[global_idx] = (gid, local_idx)
            local_to_global[gid][local_idx] = global_idx

    max_leaves = max(len(v) for v in group_to_leaves.values())

    return {
        "group_to_leaves": dict(group_to_leaves),
        "global_to_local": global_to_local,
        "local_to_global": dict(local_to_global),
        "op_name_to_group": op_to_group,
        "max_leaves_per_group": max_leaves,
        "num_groups": group_counter,
    }


def determine_ego_is_a(sample) -> Optional[bool]:
    """Phase 5와 동일한 시점 결정 로직.

    Args:
        sample: AccidentSample 인스턴스.

    Returns:
        True=촬영자A, False=촬영자B, None=스킵.
    """
    for img_label in sample.image_labels:
        for obj in img_label.get("objects", []):
            if obj.get("isObjectB", False):
                return True
            if obj.get("isObjectA", False):
                return False
    return None


def filter_valid_samples(
    samples,
    leaves: List[Dict],
    index_info: Dict,
) -> List[Dict]:
    """유효 샘플 필터링 및 leaf label 계산.

    Phase 5와 동일 조건: bb + pov=1 + isObjectA/B 존재.
    추가로 GT object/place → group_id → local_leaf_idx 계산.

    Args:
        samples: AccidentSample 리스트.
        leaves: ProgressMatcher.leaves 리스트.
        index_info: build_leaf_index() 반환값.

    Returns:
        각 요소가 아래 키를 갖는 딕셔너리 리스트:
        {
            "sample": AccidentSample,
            "ego_is_a": bool,
            "group_id": int,
            "local_leaf_idx": int,
            "global_leaf_idx": int,
            "negligence_a": int,
            "negligence_b": int,
        }
    """
    op_name_to_group = index_info["op_name_to_group"]
    group_to_leaves = index_info["group_to_leaves"]
    global_to_local = index_info["global_to_local"]

    # GT type → global_leaf_idx 역매핑 (type 필드 기준)
    type_to_global: Dict[int, int] = {}
    for global_idx, leaf in enumerate(leaves):
        t = leaf.get("type")
        if t is not None:
            type_to_global[int(t)] = global_idx

    valid = []
    skipped_filter = 0
    skipped_no_group = 0
    skipped_no_leaf = 0

    for sample in samples:
        video_info = sample.video_label.get("video", {})

        # filming_way / pov 필터
        if video_info.get("filming_way") != _VALID_FILMING_WAY:
            skipped_filter += 1
            continue
        if int(video_info.get("video_point_of_view", 0)) != _VALID_POV:
            skipped_filter += 1
            continue

        ego_is_a = determine_ego_is_a(sample)
        if ego_is_a is None:
            skipped_filter += 1
            continue

        # GT object / place → group_id
        object_id = video_info.get("accident_object")
        place_id = video_info.get("accident_place")
        if object_id is None or place_id is None:
            skipped_no_group += 1
            continue

        # object/place 이름 → group_id
        from src.models.progress_matcher import ProgressMatcher
        # 이름 직접 매핑 대신 leaves에서 검색
        # op_name_to_group 키가 (object_name, place_name)이므로
        # object_id/place_id → 이름 변환 필요. 아래서 처리
        object_id = int(object_id)
        place_id = int(place_id)

        # GT accident_type → global_leaf_idx
        gt_type_raw = video_info.get("traffic_accident_type")
        if gt_type_raw is None:
            skipped_no_leaf += 1
            continue
        try:
            gt_type = int(gt_type_raw)
        except (ValueError, TypeError):
            skipped_no_leaf += 1
            continue

        global_idx = type_to_global.get(gt_type)
        if global_idx is None:
            skipped_no_leaf += 1
            continue

        if global_idx not in global_to_local:
            skipped_no_leaf += 1
            continue

        group_id, local_idx = global_to_local[global_idx]

        valid.append({
            "sample": sample,
            "ego_is_a": ego_is_a,
            "group_id": group_id,
            "local_leaf_idx": local_idx,
            "global_leaf_idx": global_idx,
            "negligence_a": int(leaves[global_idx]["negligence_A"]),
            "negligence_b": int(leaves[global_idx]["negligence_B"]),
        })

    logger.info(
        f"필터링 결과: 전체 {len(samples)} → 유효 {len(valid)} "
        f"(필터제외 {skipped_filter}, 그룹없음 {skipped_no_group}, leaf없음 {skipped_no_leaf})"
    )
    return valid


class VideoLeafDataset(Dataset):
    """영상 → (frames_tensor, group_id, local_leaf_idx) 데이터셋.

    Attributes:
        items: filter_valid_samples() 반환 리스트.
        index_info: build_leaf_index() 반환 딕셔너리.
        n_frames: 프레임 샘플링 수.
        late_bias: 후반부 편향 비율.
        img_size: 리사이즈 해상도.
        augment: 학습용 augmentation 적용 여부.
        mean: ImageNet 정규화 평균.
        std: ImageNet 정규화 표준편차.
    """

    # ImageNet 정규화 상수
    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        items: List[Dict],
        index_info: Dict,
        n_frames: int = 16,
        late_bias: float = 0.7,
        img_size: int = 224,
        augment: bool = False,
    ) -> None:
        """VideoLeafDataset을 초기화한다.

        Args:
            items: filter_valid_samples() 반환 리스트.
            index_info: build_leaf_index() 반환 딕셔너리.
            n_frames: 프레임 샘플링 수.
            late_bias: 후반부 편향 비율.
            img_size: 리사이즈 해상도 (정사각형).
            augment: True이면 학습용 augmentation 적용.
        """
        self.items = items
        self.index_info = index_info
        self.n_frames = n_frames
        self.late_bias = late_bias
        self.img_size = img_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int, int, int]:
        """샘플을 반환한다.

        Returns:
            (frames_tensor, group_id, local_leaf_idx, negligence_a, negligence_b)
            frames_tensor: (n_frames, 3, img_size, img_size) float32 텐서.
        """
        item = self.items[idx]
        sample = item["sample"]

        frames = extract_keyframes(
            sample.video_path,
            n_frames=self.n_frames,
            late_bias=self.late_bias,
        )

        frames_tensor = self._process_frames(frames)

        return (
            frames_tensor,
            item["group_id"],
            item["local_leaf_idx"],
            item["negligence_a"],
            item["negligence_b"],
        )

    def _process_frames(self, frames: List[np.ndarray]) -> torch.Tensor:
        """프레임 리스트를 정규화된 텐서로 변환한다.

        프레임 수가 n_frames보다 적으면 마지막 프레임으로 패딩한다.
        비어있으면 영프레임 텐서 반환.

        Args:
            frames: BGR numpy 배열 리스트.

        Returns:
            (n_frames, 3, img_size, img_size) float32 텐서.
        """
        processed = []
        for frame in frames:
            frame = cv2.resize(frame, (self.img_size, self.img_size))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = frame.astype(np.float32) / 255.0

            if self.augment:
                frame = self._augment(frame)

            frame = (frame - self._MEAN) / self._STD
            processed.append(frame)  # (H, W, 3)

        if not processed:
            return torch.zeros(self.n_frames, 3, self.img_size, self.img_size)

        # 패딩: n_frames에 맞게 마지막 프레임 반복
        while len(processed) < self.n_frames:
            processed.append(processed[-1])

        # (n_frames, H, W, 3) → (n_frames, 3, H, W)
        arr = np.stack(processed[:self.n_frames], axis=0)
        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2)
        return tensor.float()

    def _augment(self, frame: np.ndarray) -> np.ndarray:
        """학습용 augmentation을 적용한다.

        Args:
            frame: (H, W, 3) float32, 0~1 정규화된 RGB 이미지.

        Returns:
            augmentation 적용된 이미지.
        """
        # ColorJitter: brightness, contrast
        if np.random.rand() < 0.5:
            factor = np.random.uniform(0.8, 1.2)
            frame = np.clip(frame * factor, 0.0, 1.0)
        if np.random.rand() < 0.5:
            mean = frame.mean()
            factor = np.random.uniform(0.8, 1.2)
            frame = np.clip((frame - mean) * factor + mean, 0.0, 1.0)

        # RandomHorizontalFlip (p=0.2): 낮게 유지 (좌우 의미 보존)
        if np.random.rand() < 0.2:
            frame = frame[:, ::-1, :].copy()

        return frame


def compute_sample_weights(items: List[Dict]) -> List[float]:
    """WeightedRandomSampler용 샘플 가중치를 계산한다.

    가중치 = 1 / (해당 그룹 내 local_leaf_idx 출현 빈도).
    희소 leaf에 높은 가중치를 부여해 미니배치 내 균형을 맞춘다.

    Args:
        items: filter_valid_samples() 반환 리스트.

    Returns:
        각 샘플의 가중치 리스트 (items와 같은 길이).
    """
    # (group_id, local_leaf_idx) 출현 횟수
    counts: Counter = Counter(
        (item["group_id"], item["local_leaf_idx"]) for item in items
    )
    weights = [
        1.0 / counts[(item["group_id"], item["local_leaf_idx"])]
        for item in items
    ]
    return weights
