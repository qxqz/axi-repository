"""Phase 9용 PyTorch Dataset.

Phase 8의 VideoHierarchicalDataset을 상속하여 optical flow / depth .npy 로딩을 추가한다.
flow_dir=None이면 zeros tensor를 반환 → Phase 9-A(flow only)와 9-B(flow+depth) 전환이
CONFIG 한 줄 변경으로 가능하다.

__getitem__ 반환 (10-tuple):
    (slow_frames, fast_frames, flow_frames, depth_frames,
     group_id, feature_id, a_progress_id, b_progress_id,
     negligence_a, negligence_b)

    flow_frames  : (T_flow, 2, H_f, W_f) float32 텐서  — 없으면 zeros
    depth_frames : (T_slow, 1, H_d, W_d) float32 텐서  — 없으면 zeros
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.data.video_dataset_v2 import VideoHierarchicalDataset

logger = logging.getLogger(__name__)


class MotionAwareDataset(VideoHierarchicalDataset):
    """SlowFast + optical flow (+ depth) 입력을 지원하는 데이터셋.

    VideoHierarchicalDataset을 상속하며, 기존 8-tuple에 flow/depth 텐서를 추가한다.
    flow .npy 파일이 없는 샘플은 zeros tensor로 graceful degradation.

    Args:
        items: filter_valid_samples_v2() 반환 리스트.
        flow_dir: residual flow .npy 저장 디렉토리.
                  None이면 flow를 zeros tensor로 반환.
        depth_dir: depth .npy 저장 디렉토리.
                   None이면 depth를 zeros tensor로 반환.
        t_flow: flow 프레임 수 (= t_fast - 1).
        flow_size: flow 해상도 (H=W).
        depth_size: depth 해상도 (H=W).
        **kwargs: VideoHierarchicalDataset 파라미터 그대로 전달
                  (t_slow, t_fast, slow_size, fast_size, late_bias, augment).
    """

    def __init__(
        self,
        items: List[Dict],
        flow_dir: Optional[str] = None,
        depth_dir: Optional[str] = None,
        t_flow: int = 31,
        flow_size: int = 48,
        depth_size: int = 56,
        **kwargs,
    ) -> None:
        super().__init__(items, **kwargs)
        self.flow_dir = Path(flow_dir) if flow_dir is not None else None
        self.depth_dir = Path(depth_dir) if depth_dir is not None else None
        self.t_flow = t_flow
        self.flow_size = flow_size
        self.depth_size = depth_size

        # 통계 카운터 (로딩 실패 추적)
        self._flow_miss = 0
        self._depth_miss = 0

    def __getitem__(self, idx: int) -> Tuple:
        # 부모 클래스 호출 → 기존 8-tuple
        base = super().__getitem__(idx)

        # flow / depth 로드
        flow_t = self._load_flow(idx)
        depth_t = self._load_depth(idx)

        # 반환: (slow, fast, flow, depth, grp, feat, a, b, neg_a, neg_b)
        return (base[0], base[1], flow_t, depth_t) + base[2:]

    # ── 내부 로딩 메서드 ──────────────────────────────────────────────────

    def _load_flow(self, idx: int) -> torch.Tensor:
        """residual flow .npy 로드.

        Returns:
            (T_flow, 2, H_f, W_f) float32 텐서.
            파일 없거나 로드 실패 시 zeros.
        """
        zeros = torch.zeros(self.t_flow, 2, self.flow_size, self.flow_size)

        if self.flow_dir is None:
            return zeros

        item = self.items[idx]
        video_id = Path(str(item["sample"].video_path)).stem
        npy_path = self.flow_dir / f"{video_id}_flow.npy"

        if not npy_path.exists():
            self._flow_miss += 1
            if self._flow_miss <= 5:
                logger.warning(f"flow 파일 없음: {npy_path}")
            return zeros

        try:
            arr = np.load(str(npy_path))  # (T, 2, H, W) float16
            arr = arr.astype(np.float32)

            # shape 검증 및 조정
            T_actual = arr.shape[0]
            if T_actual < self.t_flow:
                # 부족하면 마지막 반복 패딩
                pad = np.repeat(arr[-1:], self.t_flow - T_actual, axis=0)
                arr = np.concatenate([arr, pad], axis=0)
            else:
                arr = arr[:self.t_flow]

            return torch.from_numpy(arr)

        except Exception as e:
            logger.warning(f"flow 로드 실패 ({npy_path}): {e}")
            return zeros

    def _load_depth(self, idx: int) -> torch.Tensor:
        """depth .npy 로드.

        Returns:
            (T_slow, 1, H_d, W_d) float32 텐서.
            파일 없거나 로드 실패 시 zeros.
        """
        zeros = torch.zeros(self.t_slow, 1, self.depth_size, self.depth_size)

        if self.depth_dir is None:
            return zeros

        item = self.items[idx]
        video_id = Path(str(item["sample"].video_path)).stem
        npy_path = self.depth_dir / f"{video_id}_depth.npy"

        if not npy_path.exists():
            self._depth_miss += 1
            if self._depth_miss <= 5:
                logger.warning(f"depth 파일 없음: {npy_path}")
            return zeros

        try:
            arr = np.load(str(npy_path))  # (T, 1, H, W) float16
            arr = arr.astype(np.float32)
            return torch.from_numpy(arr[:self.t_slow])
        except Exception as e:
            logger.warning(f"depth 로드 실패 ({npy_path}): {e}")
            return zeros
