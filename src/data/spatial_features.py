"""프레임별 이미지 라벨 bbox에서 spatial relationship feature를 추출한다.

AIHUB 이미지 라벨 형식:
    objects[]: {bbox: [x, y, w, h], category: str, isObjectA: bool, isObjectB: bool}
    bbox 좌표: COCO 형식 (좌상단 x, y, width, height), 이미지 크기는 width/height 필드.

추출되는 feature (프레임당 12-dim):
    [0-1] A bbox 중심 (cx, cy) — 이미지 크기로 정규화
    [2-3] B bbox 중심 (cx, cy) — 정규화
    [4-5] A→B 상대 위치 (dx, dy) — 정규화
    [6]   A bbox 면적 비율 (area_a / image_area)
    [7]   B bbox 면적 비율
    [8]   A/B 면적 비 (area_b / area_a, 클램핑)
    [9]   A-B 중심간 L2 거리 (정규화)
    [10]  A/B bbox IoU
    [11]  B bbox가 화면 중앙에 있는지 (중앙 근접도)
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

# 프레임당 spatial feature 차원
SPATIAL_DIM_PER_FRAME = 12
# 시퀀스 요약 후 최종 차원: per_frame_mean(12) + temporal_gradient(12) = 24
SPATIAL_FEAT_DIM = SPATIAL_DIM_PER_FRAME * 2


def _extract_ab_bbox(
    objects: List[Dict],
) -> Tuple[Optional[List[float]], Optional[List[float]]]:
    """objects 배열에서 A/B의 bbox를 찾는다.

    Returns:
        (bbox_a, bbox_b): 각각 [x, y, w, h] 또는 None.
    """
    bbox_a = None
    bbox_b = None
    for obj in objects:
        if obj.get("isObjectA", False) and bbox_a is None:
            bbox_a = obj["bbox"]
        if obj.get("isObjectB", False) and bbox_b is None:
            bbox_b = obj["bbox"]
        if bbox_a is not None and bbox_b is not None:
            break
    return bbox_a, bbox_b


def _compute_iou(
    bbox1: List[float], bbox2: List[float],
) -> float:
    """두 bbox(COCO 형식)의 IoU를 계산한다."""
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2

    # 좌상단-우하단 변환
    ax1, ay1, ax2, ay2 = x1, y1, x1 + w1, y1 + h1
    bx1, by1, bx2, by2 = x2, y2, x2 + w2, y2 + h2

    # 교집합
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


def extract_frame_spatial_feature(
    image_label: Dict,
) -> np.ndarray:
    """단일 프레임의 이미지 라벨에서 spatial feature 벡터를 추출한다.

    A 또는 B bbox가 없으면 zero vector 반환.

    Args:
        image_label: 이미지 라벨 JSON dict.

    Returns:
        (SPATIAL_DIM_PER_FRAME,) float32 배열.
    """
    feat = np.zeros(SPATIAL_DIM_PER_FRAME, dtype=np.float32)

    objects = image_label.get("objects", [])
    if not objects:
        return feat

    img_w = float(image_label.get("width", 1920))
    img_h = float(image_label.get("height", 1080))
    img_area = img_w * img_h

    bbox_a, bbox_b = _extract_ab_bbox(objects)

    if bbox_a is None or bbox_b is None:
        return feat

    # A bbox 중심 (정규화)
    ax, ay, aw, ah = bbox_a
    a_cx = (ax + aw / 2.0) / img_w
    a_cy = (ay + ah / 2.0) / img_h

    # B bbox 중심 (정규화)
    bx, by, bw, bh = bbox_b
    b_cx = (bx + bw / 2.0) / img_w
    b_cy = (by + bh / 2.0) / img_h

    # 면적 비율
    area_a = (aw * ah) / img_area
    area_b = (bw * bh) / img_area

    # A/B 면적 비 (B가 A보다 얼마나 큰지, 클램핑)
    area_ratio = min(area_b / max(area_a, 1e-6), 10.0) / 10.0

    # 중심간 L2 거리 (정규화, 대각선 길이 기준)
    diag = np.sqrt(1.0 + (img_h / img_w) ** 2)  # 정규화 좌표계 대각선 ≈ 1.17
    dist = np.sqrt((b_cx - a_cx) ** 2 + (b_cy - a_cy) ** 2) / diag

    # IoU
    iou = _compute_iou(bbox_a, bbox_b)

    # B의 화면 중앙 근접도 (0~1, 중앙=1)
    center_proximity = 1.0 - 2.0 * np.sqrt((b_cx - 0.5) ** 2 + (b_cy - 0.5) ** 2)
    center_proximity = max(0.0, center_proximity)

    feat[0] = a_cx
    feat[1] = a_cy
    feat[2] = b_cx
    feat[3] = b_cy
    feat[4] = b_cx - a_cx  # dx (양수=B가 오른쪽)
    feat[5] = b_cy - a_cy  # dy (양수=B가 아래)
    feat[6] = area_a
    feat[7] = area_b
    feat[8] = area_ratio
    feat[9] = dist
    feat[10] = iou
    feat[11] = center_proximity

    return feat


def extract_sequence_spatial_feature(
    image_labels: List[Dict],
    frame_indices: List[int],
) -> np.ndarray:
    """프레임 시퀀스에 대해 spatial feature를 추출하고 요약한다.

    Args:
        image_labels: 전체 이미지 라벨 리스트 (프레임 순).
        frame_indices: 사용할 프레임 인덱스 리스트 (Slow pathway 기준).

    Returns:
        (SPATIAL_FEAT_DIM,) float32 배열 = temporal_mean(12) + temporal_gradient(12).
    """
    n_labels = len(image_labels)

    # 프레임별 feature 추출
    frame_feats = []
    for idx in frame_indices:
        if 0 <= idx < n_labels:
            feat = extract_frame_spatial_feature(image_labels[idx])
        else:
            feat = np.zeros(SPATIAL_DIM_PER_FRAME, dtype=np.float32)
        frame_feats.append(feat)

    frame_feats = np.stack(frame_feats, axis=0)  # (T, 12)

    # temporal mean
    temporal_mean = frame_feats.mean(axis=0)  # (12,)

    # temporal gradient (마지막 - 처음, 시간 변화 방향)
    if len(frame_feats) >= 2:
        temporal_grad = frame_feats[-1] - frame_feats[0]
    else:
        temporal_grad = np.zeros(SPATIAL_DIM_PER_FRAME, dtype=np.float32)

    return np.concatenate([temporal_mean, temporal_grad]).astype(np.float32)
