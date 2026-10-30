"""Phase 25: Trajectory Temporal Encoder.

GT bbox 시계열을 1D-CNN으로 인코딩하여 차량 동적 패턴을 캡쳐한다.
Phase 22의 20-dim 요약 통계와 달리, 시계열 자체를 인코딩하여
temporal dynamics를 보존한다.

입력 시계열 (T=16, 17채널):
    A차: cx, cy, area, w, h (5d)
    B차: cx, cy, area, w, h (5d)
    rel_dist, rel_dx, rel_dy (3d)
    A_vx, A_vy (2d)
    B_vx, B_vy (2d)
"""

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from src.data.spatial_features import _extract_ab_bbox

# 기본 시계열 길이
TRAJ_T = 16
# 채널 수
TRAJ_CHANNELS = 17
# 인코더 출력 차원
TRAJ_OUT_DIM = 64


def extract_trajectory_sequence(
    image_labels: List[Dict],
    T: int = TRAJ_T,
) -> np.ndarray:
    """이미지 라벨에서 (T, 17) trajectory 시계열을 추출한다.

    Args:
        image_labels: 프레임 순서대로 정렬된 이미지 라벨 리스트.
        T: 리샘플링 타임스텝 수.

    Returns:
        (T, 17) float32 배열.
    """
    # 프레임별 raw bbox 추출
    a_cx_list, a_cy_list, a_area_list, a_w_list, a_h_list = [], [], [], [], []
    b_cx_list, b_cy_list, b_area_list, b_w_list, b_h_list = [], [], [], [], []
    a_present, b_present = [], []

    for label in image_labels:
        img_w = float(label.get("width", 1920))
        img_h = float(label.get("height", 1080))
        img_area = img_w * img_h

        objects = label.get("objects", [])
        bbox_a, bbox_b = _extract_ab_bbox(objects) if objects else (None, None)

        if bbox_a is not None:
            ax, ay, aw, ah = bbox_a
            a_cx_list.append((ax + aw / 2.0) / img_w)
            a_cy_list.append((ay + ah / 2.0) / img_h)
            a_area_list.append((aw * ah) / img_area)
            a_w_list.append(aw / img_w)
            a_h_list.append(ah / img_h)
            a_present.append(True)
        else:
            a_cx_list.append(0.0)
            a_cy_list.append(0.0)
            a_area_list.append(0.0)
            a_w_list.append(0.0)
            a_h_list.append(0.0)
            a_present.append(False)

        if bbox_b is not None:
            bx, by, bw, bh = bbox_b
            b_cx_list.append((bx + bw / 2.0) / img_w)
            b_cy_list.append((by + bh / 2.0) / img_h)
            b_area_list.append((bw * bh) / img_area)
            b_w_list.append(bw / img_w)
            b_h_list.append(bh / img_h)
            b_present.append(True)
        else:
            b_cx_list.append(0.0)
            b_cy_list.append(0.0)
            b_area_list.append(0.0)
            b_w_list.append(0.0)
            b_h_list.append(0.0)
            b_present.append(False)

    n_frames = len(image_labels)
    if n_frames == 0:
        return np.zeros((T, TRAJ_CHANNELS), dtype=np.float32)

    # numpy 배열 변환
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

    # 10개 기본 채널: (n_frames, 10)
    base = np.stack([
        a_cx, a_cy, a_area, a_w, a_h,
        b_cx, b_cy, b_area, b_w, b_h,
    ], axis=1)  # (n_frames, 10)

    # derived 채널 계산
    rel_dx = a_cx - b_cx  # (n_frames,)
    rel_dy = a_cy - b_cy
    rel_dist = np.sqrt(rel_dx ** 2 + rel_dy ** 2 + 1e-8)

    # 속도 (diff, 첫 프레임은 0)
    if n_frames >= 2:
        a_vx = np.concatenate([[0.0], np.diff(a_cx)])
        a_vy = np.concatenate([[0.0], np.diff(a_cy)])
        b_vx = np.concatenate([[0.0], np.diff(b_cx)])
        b_vy = np.concatenate([[0.0], np.diff(b_cy)])
    else:
        a_vx = a_vy = b_vx = b_vy = np.zeros(n_frames, dtype=np.float32)

    derived = np.stack([
        rel_dist, rel_dx, rel_dy,
        a_vx, a_vy, b_vx, b_vy,
    ], axis=1)  # (n_frames, 7)

    full = np.concatenate([base, derived], axis=1)  # (n_frames, 17)

    # T 타임스텝으로 리샘플링 (선형 보간)
    if n_frames == T:
        return full.astype(np.float32)

    resampled = np.zeros((T, TRAJ_CHANNELS), dtype=np.float32)
    for c in range(TRAJ_CHANNELS):
        resampled[:, c] = np.interp(
            np.linspace(0, n_frames - 1, T),
            np.arange(n_frames),
            full[:, c],
        )

    return resampled


class TrajectoryEncoder(nn.Module):
    """1D-CNN 기반 trajectory 시계열 인코더.

    입력: (B, C=17, T=16) — 채널 우선
    출력: (B, 64) — 압축된 trajectory feature

    파라미터: ~20K (VRAM 영향 무시 가능)
    """

    def __init__(
        self,
        in_channels: int = TRAJ_CHANNELS,
        out_dim: int = TRAJ_OUT_DIM,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Linear(64, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파.

        Args:
            x: (B, C, T) 시계열 텐서.

        Returns:
            (B, out_dim) trajectory feature.
        """
        h = self.encoder(x)       # (B, 64, 1)
        h = h.squeeze(-1)         # (B, 64)
        return self.fc(h)         # (B, out_dim)
