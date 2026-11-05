"""Phase 30: Ego Motion 보정 기반 Trajectory 추출.

1인칭 블랙박스 영상에서 연속 프레임 간 homography를 추정하여
카메라 ego motion을 보정한다. bbox 좌표를 "첫 프레임 기준"으로
변환함으로써 상대차의 순수 움직임만 캡쳐한다.

방법:
    1. 연속 프레임 쌍에서 ORB 특징점 매칭 → homography 추정
    2. 누적 homography로 모든 프레임을 첫 프레임 좌표계로 변환
    3. 보정된 bbox 좌표로 trajectory 시계열 생성

Phase 25와의 차이:
    - Phase 25: raw pixel bbox → ego motion + 상대차 움직임 혼재
    - Phase 30: ego-compensated bbox → 순수 상대차 움직임만 보존
"""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.data.spatial_features import _extract_ab_bbox
from src.models.trajectory_encoder import TRAJ_CHANNELS, TRAJ_T


def estimate_homography(
    frame_prev: np.ndarray,
    frame_curr: np.ndarray,
    max_features: int = 500,
    good_match_ratio: float = 0.7,
    min_matches: int = 10,
) -> Optional[np.ndarray]:
    """연속 프레임 간 homography 추정 (ORB + BFMatcher).

    Args:
        frame_prev: 이전 프레임 (BGR).
        frame_curr: 현재 프레임 (BGR).
        max_features: ORB 특징점 최대 수.
        good_match_ratio: Lowe's ratio test 기준.
        min_matches: 최소 매칭 수.

    Returns:
        (3, 3) homography 행렬. 실패 시 단위행렬 반환.
    """
    gray_prev = cv2.cvtColor(frame_prev, cv2.COLOR_BGR2GRAY)
    gray_curr = cv2.cvtColor(frame_curr, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=max_features)
    kp1, des1 = orb.detectAndCompute(gray_prev, None)
    kp2, des2 = orb.detectAndCompute(gray_curr, None)

    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        return np.eye(3, dtype=np.float64)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(des1, des2, k=2)

    good = []
    for m_pair in matches:
        if len(m_pair) == 2:
            m, n = m_pair
            if m.distance < good_match_ratio * n.distance:
                good.append(m)

    if len(good) < min_matches:
        return np.eye(3, dtype=np.float64)

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
    if H is None:
        return np.eye(3, dtype=np.float64)

    return H


def compensate_bbox_point(
    cx: float, cy: float, H_cumul: np.ndarray,
) -> Tuple[float, float]:
    """bbox 중심점을 누적 homography로 첫 프레임 좌표계로 변환."""
    pt = np.array([cx, cy, 1.0], dtype=np.float64)
    transformed = H_cumul @ pt
    w = transformed[2]
    if abs(w) < 1e-8:
        return cx, cy
    return float(transformed[0] / w), float(transformed[1] / w)


def extract_ego_compensated_trajectory(
    video_path: str,
    image_labels: List[Dict],
    T: int = TRAJ_T,
    sample_stride: int = 1,
) -> np.ndarray:
    """ego motion 보정된 (T, 17) trajectory 시계열을 추출한다.

    Args:
        video_path: 비디오 파일 경로.
        image_labels: 프레임 순서대로 정렬된 이미지 라벨 리스트.
        T: 리샘플링 타임스텝 수.
        sample_stride: 프레임 샘플링 간격 (기본=1, 모든 프레임 사용).

    Returns:
        (T, 17) float32 배열. 영상 로드 실패 시 zero 배열 반환.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.zeros((T, TRAJ_CHANNELS), dtype=np.float32)

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_labels = len(image_labels)

    if n_labels == 0:
        cap.release()
        return np.zeros((T, TRAJ_CHANNELS), dtype=np.float32)

    # 프레임 인덱스: 라벨 수와 비디오 프레임 수 중 작은 쪽 기준
    n_frames = min(n_labels, total_video_frames)

    # 샘플링할 프레임 인덱스 (stride 적용)
    frame_indices = list(range(0, n_frames, sample_stride))
    if not frame_indices:
        cap.release()
        return np.zeros((T, TRAJ_CHANNELS), dtype=np.float32)

    # 프레임 읽기 + homography 추정
    frames = []
    for fi in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, frame = cap.read()
        if ret:
            # 속도를 위해 작은 해상도로 리사이즈
            h, w = frame.shape[:2]
            scale = min(480.0 / h, 640.0 / w, 1.0)
            if scale < 1.0:
                small = cv2.resize(frame, None, fx=scale, fy=scale)
            else:
                small = frame
                scale = 1.0
            frames.append((small, scale, w, h))
        else:
            frames.append(None)
    cap.release()

    # 누적 homography 계산 (첫 프레임 기준)
    n = len(frame_indices)
    H_cumuls = [np.eye(3, dtype=np.float64)]  # 첫 프레임 = 단위행렬

    for i in range(1, n):
        if frames[i] is None or frames[i - 1] is None:
            H_cumuls.append(H_cumuls[-1].copy())
            continue

        small_prev, scale_prev, _, _ = frames[i - 1]
        small_curr, scale_curr, _, _ = frames[i]

        H_local = estimate_homography(small_prev, small_curr)

        # 원본 해상도로 스케일 변환
        S = np.diag([1.0 / scale_curr, 1.0 / scale_curr, 1.0])
        S_inv = np.diag([scale_prev, scale_prev, 1.0])
        H_orig = S @ H_local @ S_inv

        H_cumuls.append(H_cumuls[-1] @ H_orig)

    # ego-compensated bbox trajectory 추출
    a_cx_list, a_cy_list, a_area_list, a_w_list, a_h_list = [], [], [], [], []
    b_cx_list, b_cy_list, b_area_list, b_w_list, b_h_list = [], [], [], [], []

    for idx_i, fi in enumerate(frame_indices):
        if fi >= n_labels:
            break

        label = image_labels[fi]
        img_w = float(label.get("width", 1920))
        img_h = float(label.get("height", 1080))
        img_area = img_w * img_h

        objects = label.get("objects", [])
        bbox_a, bbox_b = _extract_ab_bbox(objects) if objects else (None, None)

        H_c = H_cumuls[idx_i]

        if bbox_a is not None:
            ax, ay, aw, ah = bbox_a
            raw_cx = ax + aw / 2.0
            raw_cy = ay + ah / 2.0
            comp_cx, comp_cy = compensate_bbox_point(raw_cx, raw_cy, H_c)
            a_cx_list.append(comp_cx / img_w)
            a_cy_list.append(comp_cy / img_h)
            a_area_list.append((aw * ah) / img_area)
            a_w_list.append(aw / img_w)
            a_h_list.append(ah / img_h)
        else:
            a_cx_list.append(0.0)
            a_cy_list.append(0.0)
            a_area_list.append(0.0)
            a_w_list.append(0.0)
            a_h_list.append(0.0)

        if bbox_b is not None:
            bx, by, bw, bh = bbox_b
            raw_cx = bx + bw / 2.0
            raw_cy = by + bh / 2.0
            comp_cx, comp_cy = compensate_bbox_point(raw_cx, raw_cy, H_c)
            b_cx_list.append(comp_cx / img_w)
            b_cy_list.append(comp_cy / img_h)
            b_area_list.append((bw * bh) / img_area)
            b_w_list.append(bw / img_w)
            b_h_list.append(bh / img_h)
        else:
            b_cx_list.append(0.0)
            b_cy_list.append(0.0)
            b_area_list.append(0.0)
            b_w_list.append(0.0)
            b_h_list.append(0.0)

    actual_n = len(a_cx_list)
    if actual_n == 0:
        return np.zeros((T, TRAJ_CHANNELS), dtype=np.float32)

    # numpy 변환 + derived 채널
    a_cx = np.array(a_cx_list, dtype=np.float32)
    a_cy = np.array(a_cy_list, dtype=np.float32)
    a_area = np.array(a_area_list, dtype=np.float32)
    a_w = np.array(a_w_list, dtype=np.float32)
    a_h = np.array(a_h_list, dtype=np.float32)
    b_cx = np.array(b_cx_list, dtype=np.float32)
    b_cy = np.array(b_cy_list, dtype=np.float32)
    b_area = np.array(b_area_list, dtype=np.float32)
    b_w = np.array(b_w_list, dtype=np.float32)
    b_h = np.array(b_h_list, dtype=np.float32)

    base = np.stack([
        a_cx, a_cy, a_area, a_w, a_h,
        b_cx, b_cy, b_area, b_w, b_h,
    ], axis=1)  # (n, 10)

    rel_dx = a_cx - b_cx
    rel_dy = a_cy - b_cy
    rel_dist = np.sqrt(rel_dx ** 2 + rel_dy ** 2 + 1e-8)

    if actual_n >= 2:
        a_vx = np.concatenate([[0.0], np.diff(a_cx)])
        a_vy = np.concatenate([[0.0], np.diff(a_cy)])
        b_vx = np.concatenate([[0.0], np.diff(b_cx)])
        b_vy = np.concatenate([[0.0], np.diff(b_cy)])
    else:
        a_vx = a_vy = b_vx = b_vy = np.zeros(actual_n, dtype=np.float32)

    derived = np.stack([
        rel_dist, rel_dx, rel_dy,
        a_vx, a_vy, b_vx, b_vy,
    ], axis=1)  # (n, 7)

    full = np.concatenate([base, derived], axis=1)  # (n, 17)

    # T 타임스텝으로 리샘플링
    if actual_n == T:
        return full.astype(np.float32)

    resampled = np.zeros((T, TRAJ_CHANNELS), dtype=np.float32)
    for c in range(TRAJ_CHANNELS):
        resampled[:, c] = np.interp(
            np.linspace(0, actual_n - 1, T),
            np.arange(actual_n),
            full[:, c],
        )

    return resampled
