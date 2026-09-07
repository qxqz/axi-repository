"""비디오에서 키프레임을 추출하는 모듈.

사고 영상의 후반부(충돌 직전)에 더 많은 프레임을 샘플링하여
사고 상황을 더 잘 포착한다.
"""

import base64
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


def extract_keyframes(
    video_path: str,
    n_frames: int = 5,
    late_bias: float = 0.6,
) -> List[np.ndarray]:
    """비디오에서 키프레임을 추출한다.

    후반부 ``late_bias`` 비율 구간에서 전체 프레임의 절반 이상을 샘플링하여
    충돌 직전 프레임이 포함될 가능성을 높인다.

    Args:
        video_path: 비디오 파일 경로.
        n_frames: 추출할 총 프레임 수.
        late_bias: 후반부 비율 (0.6 → 전체의 60% 이후 구간).

    Returns:
        BGR 포맷 numpy 배열 리스트. 비디오를 열 수 없으면 빈 리스트 반환.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    # 후반부에 더 많은 프레임 배정
    n_late = max(1, int(n_frames * late_bias))
    n_early = n_frames - n_late

    early_end = int(total_frames * (1 - late_bias))
    late_start = early_end

    early_indices = _linspace_indices(0, early_end, n_early)
    late_indices = _linspace_indices(late_start, total_frames, n_late)
    frame_indices = sorted(set(early_indices + late_indices))

    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)

    cap.release()
    return frames


def _linspace_indices(start: int, end: int, n: int) -> List[int]:
    """[start, end) 구간에서 n개의 균등 정수 인덱스를 반환한다.

    Args:
        start: 시작 인덱스 (포함).
        end: 끝 인덱스 (미포함).
        n: 추출할 인덱스 수.

    Returns:
        정수 인덱스 리스트.
    """
    if n <= 0 or end <= start:
        return []
    if n == 1:
        return [start]
    step = (end - start) / n
    return [int(start + i * step) for i in range(n)]


def encode_frame_base64(frame: np.ndarray, quality: int = 85) -> str:
    """BGR 프레임을 JPEG base64 문자열로 인코딩한다.

    Args:
        frame: BGR 포맷 numpy 배열.
        quality: JPEG 압축 품질 (0~100).

    Returns:
        base64 인코딩된 JPEG 문자열.

    Raises:
        ValueError: 인코딩 실패 시.
    """
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    success, buffer = cv2.imencode(".jpg", frame, encode_params)
    if not success:
        raise ValueError("프레임 JPEG 인코딩 실패")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def frames_to_base64(frames: List[np.ndarray], quality: int = 85) -> List[str]:
    """프레임 리스트를 base64 문자열 리스트로 변환한다.

    Args:
        frames: BGR 포맷 numpy 배열 리스트.
        quality: JPEG 압축 품질.

    Returns:
        base64 문자열 리스트. 인코딩 실패한 프레임은 제외.
    """
    result = []
    for frame in frames:
        try:
            result.append(encode_frame_base64(frame, quality))
        except ValueError:
            continue
    return result


def get_video_info(video_path: str) -> dict:
    """비디오 메타데이터를 반환한다.

    Args:
        video_path: 비디오 파일 경로.

    Returns:
        fps, total_frames, width, height, duration_sec 키를 포함한 딕셔너리.
        비디오를 열 수 없으면 모든 값이 0인 딕셔너리 반환.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"fps": 0, "total_frames": 0, "width": 0, "height": 0, "duration_sec": 0.0}

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = total_frames / fps if fps > 0 else 0.0

    cap.release()
    return {
        "fps": fps,
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
    }
