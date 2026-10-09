"""Phase 22: GT bbox 궤적에서 continuous feature 벡터를 추출한다.

ObjectTracker의 카테고리 분류(u_turn 등) 대신,
raw 궤적 통계값을 직접 신경망에 전달하여 모델이 패턴을 학습하게 한다.

출력 벡터 (20-dim):
    B(opponent) 궤적 (10d):
        - init_cx, init_cy: 초기 위치 (처음 20% 평균)
        - final_cx, final_cy: 후기 위치 (마지막 20% 평균)
        - total_dx, total_dy: 전체 이동량
        - area_change: 면적 변화율 (접근/이탈)
        - horizontal_ratio: 수평 이동 비율
        - sign_changes_norm: 방향 전환 빈도 (정규화)
        - n_frames_norm: 프레임 수 (정규화, 최대 30)
    A(ego) 궤적 (10d): 동일 구조
"""

from typing import Dict, List, Tuple

import numpy as np

from src.data.spatial_features import _extract_ab_bbox


def _trajectory_stats(
    traj_cx: np.ndarray,
    traj_cy: np.ndarray,
    traj_area: np.ndarray,
    max_frames: float = 30.0,
) -> np.ndarray:
    """단일 궤적에서 10-dim 통계 벡터를 추출한다."""
    n = len(traj_cx)
    if n == 0:
        return np.zeros(10, dtype=np.float32)

    # 초기/후기 위치 (처음/마지막 20%)
    n_seg = max(1, n // 5)
    init_cx = float(np.mean(traj_cx[:n_seg]))
    init_cy = float(np.mean(traj_cy[:n_seg]))
    final_cx = float(np.mean(traj_cx[-n_seg:]))
    final_cy = float(np.mean(traj_cy[-n_seg:]))

    # 전체 이동량
    total_dx = final_cx - init_cx
    total_dy = final_cy - init_cy

    # 면적 변화율
    if n >= 4:
        mid = n // 2
        early_area = float(np.mean(traj_area[:mid]))
        late_area = float(np.mean(traj_area[mid:]))
        area_change = (late_area - early_area) / (early_area + 1e-8)
    else:
        area_change = 0.0

    # 수평 이동 비율
    if n >= 2:
        dx_per = np.abs(np.diff(traj_cx))
        dy_per = np.abs(np.diff(traj_cy))
        cumul_dx = float(np.sum(dx_per))
        cumul_dy = float(np.sum(dy_per))
        horizontal_ratio = cumul_dx / (cumul_dx + cumul_dy + 1e-8)
    else:
        horizontal_ratio = 0.0

    # 방향 전환 빈도
    if n >= 3:
        dx_per_frame = np.diff(traj_cx)
        signs = np.sign(dx_per_frame)
        sign_changes = float(np.sum(np.abs(np.diff(signs)) > 0))
        sign_changes_norm = sign_changes / (n - 2)
    else:
        sign_changes_norm = 0.0

    n_frames_norm = min(n, max_frames) / max_frames

    return np.array([
        init_cx, init_cy,
        final_cx, final_cy,
        total_dx, total_dy,
        np.clip(area_change, -5.0, 5.0),
        horizontal_ratio,
        sign_changes_norm,
        n_frames_norm,
    ], dtype=np.float32)


def extract_bbox_features(image_labels: List[Dict]) -> np.ndarray:
    """이미지 라벨에서 A/B bbox 궤적 feature 벡터(20-dim)를 추출한다.

    Args:
        image_labels: 프레임 순서대로 정렬된 이미지 라벨 리스트.

    Returns:
        (20,) float32 배열. [B_stats(10d), A_stats(10d)]
    """
    b_cx, b_cy, b_area = [], [], []
    a_cx, a_cy, a_area = [], [], []

    for label in image_labels:
        img_w = float(label.get("width", 1920))
        img_h = float(label.get("height", 1080))
        img_area = img_w * img_h

        objects = label.get("objects", [])
        if not objects:
            continue

        bbox_a, bbox_b = _extract_ab_bbox(objects)

        if bbox_b is not None:
            bx, by, bw, bh = bbox_b
            b_cx.append((bx + bw / 2.0) / img_w)
            b_cy.append((by + bh / 2.0) / img_h)
            b_area.append((bw * bh) / img_area)

        if bbox_a is not None:
            ax, ay, aw, ah = bbox_a
            a_cx.append((ax + aw / 2.0) / img_w)
            a_cy.append((ay + ah / 2.0) / img_h)
            a_area.append((aw * ah) / img_area)

    b_stats = _trajectory_stats(
        np.array(b_cx), np.array(b_cy), np.array(b_area),
    )
    a_stats = _trajectory_stats(
        np.array(a_cx), np.array(a_cy), np.array(a_area),
    )

    return np.concatenate([b_stats, a_stats])  # (20,)


BBOX_FEAT_DIM = 20
