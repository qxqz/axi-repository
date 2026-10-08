"""Phase 21: GT bbox 기반 Object Tracking 모듈.

이미지 라벨의 isObjectA/B bbox로부터 궤적을 추출하고,
opponent_direction, opponent_motion, ego_motion_refined 등
fact를 생성한다.

향후 YOLO detection 기반 tracking으로 교체 가능한 인터페이스.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.data.spatial_features import _extract_ab_bbox

logger = logging.getLogger(__name__)


@dataclass
class TrajectoryPoint:
    """단일 프레임의 bbox 정보."""

    frame_idx: int
    cx: float  # 정규화된 중심 x (0~1)
    cy: float  # 정규화된 중심 y (0~1)
    area: float  # 정규화된 면적 (0~1)
    w: float  # 정규화된 너비
    h: float  # 정규화된 높이


@dataclass
class TrajectoryResult:
    """궤적 분석 결과."""

    opponent_direction: str = "unknown"  # left / right / front / unknown
    opponent_motion: str = "unknown"  # straight / left_turn / right_turn / lane_change / u_turn / unknown
    ego_motion_refined: str = "unknown"  # straight / left_turn / right_turn / lane_change / u_turn / unknown
    relative_speed_change: Optional[float] = None  # 양수=접근, 음수=이탈
    collision_point: str = "unknown"  # front / side / rear / unknown
    b_trajectory: List[TrajectoryPoint] = field(default_factory=list)
    a_trajectory: List[TrajectoryPoint] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "opponent_direction": self.opponent_direction,
            "opponent_motion": self.opponent_motion,
            "ego_motion_refined": self.ego_motion_refined,
            "relative_speed_change": self.relative_speed_change,
            "collision_point": self.collision_point,
            "n_b_frames": len(self.b_trajectory),
            "n_a_frames": len(self.a_trajectory),
        }


class ObjectTracker:
    """GT bbox 기반 궤적 분석기.

    이미지 라벨의 isObjectA/B로 A/B 차량 궤적을 추출하고,
    방향/운동 특성을 판정한다.

    Args:
        min_trajectory_frames: 궤적 판정에 필요한 최소 프레임 수.
    """

    def __init__(self, min_trajectory_frames: int = 5) -> None:
        self.min_frames = min_trajectory_frames

    def track_from_labels(
        self,
        image_labels: List[Dict],
    ) -> TrajectoryResult:
        """이미지 라벨에서 A/B 궤적을 추출하고 fact를 생성한다.

        Args:
            image_labels: 프레임 순서대로 정렬된 이미지 라벨 리스트.

        Returns:
            TrajectoryResult 객체.
        """
        result = TrajectoryResult()

        if not image_labels:
            return result

        # A/B bbox 궤적 추출
        a_traj, b_traj = self._extract_trajectories(image_labels)
        result.a_trajectory = a_traj
        result.b_trajectory = b_traj

        # B(opponent) 분석
        if len(b_traj) >= self.min_frames:
            result.opponent_direction = self._classify_direction(b_traj)
            result.opponent_motion = self._classify_motion(b_traj)
            result.relative_speed_change = self._estimate_speed_change(b_traj)
            result.collision_point = self._classify_collision_point(
                a_traj, b_traj,
            )

        # A(ego) 분석 — 6분류 개선
        if len(a_traj) >= self.min_frames:
            result.ego_motion_refined = self._classify_motion(a_traj)

        logger.info(
            f"ObjectTracker: B frames={len(b_traj)}, A frames={len(a_traj)} | "
            f"opp_dir={result.opponent_direction}, opp_mot={result.opponent_motion}, "
            f"ego_ref={result.ego_motion_refined}"
        )

        return result

    # ── 궤적 추출 ────────────────────────────────────────────────────────

    def _extract_trajectories(
        self,
        image_labels: List[Dict],
    ) -> Tuple[List[TrajectoryPoint], List[TrajectoryPoint]]:
        """프레임별 A/B bbox 중심 궤적을 추출한다."""
        a_traj: List[TrajectoryPoint] = []
        b_traj: List[TrajectoryPoint] = []

        for idx, label in enumerate(image_labels):
            img_w = float(label.get("width", 1920))
            img_h = float(label.get("height", 1080))
            img_area = img_w * img_h

            objects = label.get("objects", [])
            if not objects:
                continue

            bbox_a, bbox_b = _extract_ab_bbox(objects)

            if bbox_a is not None:
                ax, ay, aw, ah = bbox_a
                a_traj.append(TrajectoryPoint(
                    frame_idx=idx,
                    cx=(ax + aw / 2.0) / img_w,
                    cy=(ay + ah / 2.0) / img_h,
                    area=(aw * ah) / img_area,
                    w=aw / img_w,
                    h=ah / img_h,
                ))

            if bbox_b is not None:
                bx, by, bw, bh = bbox_b
                b_traj.append(TrajectoryPoint(
                    frame_idx=idx,
                    cx=(bx + bw / 2.0) / img_w,
                    cy=(by + bh / 2.0) / img_h,
                    area=(bw * bh) / img_area,
                    w=bw / img_w,
                    h=bh / img_h,
                ))

        return a_traj, b_traj

    # ── 방향 판정 ────────────────────────────────────────────────────────

    def _classify_direction(
        self,
        traj: List[TrajectoryPoint],
    ) -> str:
        """상대차의 진입 방향을 판정한다.

        첫 등장 위치 + 이동 방향으로 종합 판단.
        - 화면 왼쪽(x<0.35)에서 시작하면 left
        - 화면 오른쪽(x>0.65)에서 시작하면 right
        - 중앙이면서 위쪽에서 시작하면 front
        """
        if len(traj) < 2:
            return "unknown"

        # 초기 위치 (처음 20% 프레임 평균)
        n_early = max(2, len(traj) // 5)
        early = traj[:n_early]
        init_cx = np.mean([p.cx for p in early])
        init_cy = np.mean([p.cy for p in early])

        # 이동 방향 (초기 → 후기)
        n_late = max(2, len(traj) // 5)
        late = traj[-n_late:]
        late_cx = np.mean([p.cx for p in late])

        dx = late_cx - init_cx

        # 진입 방향 판정
        if init_cx < 0.35:
            return "left"
        elif init_cx > 0.65:
            return "right"
        else:
            # 중앙 영역 — 이동 방향으로 보완
            if abs(dx) > 0.1:
                # 왼쪽으로 이동 → 오른쪽에서 온 것 (카메라 기준)
                return "right" if dx < 0 else "left"
            # 수직 이동 위주 → 정면
            return "front"

    # ── 운동 분류 ────────────────────────────────────────────────────────

    def _classify_motion(
        self,
        traj: List[TrajectoryPoint],
    ) -> str:
        """bbox 궤적으로 운동 유형을 분류한다.

        - straight: 수평 이동 적고 수직 이동 위주
        - lane_change: 수평으로 한쪽으로 이동 후 안정화
        - left_turn: 오른쪽→왼쪽 곡선 이동
        - right_turn: 왼쪽→오른쪽 곡선 이동
        - u_turn: 방향 반전
        """
        if len(traj) < self.min_frames:
            return "unknown"

        cx_arr = np.array([p.cx for p in traj])
        cy_arr = np.array([p.cy for p in traj])

        # 전체 이동량
        total_dx = cx_arr[-1] - cx_arr[0]
        total_dy = cy_arr[-1] - cy_arr[0]

        # 프레임 간 이동의 표준편차 (곡선도 측정)
        dx_per_frame = np.diff(cx_arr)
        dy_per_frame = np.diff(cy_arr)

        # 수평 이동량 (절대값 누적)
        cumul_dx = np.sum(np.abs(dx_per_frame))
        cumul_dy = np.sum(np.abs(dy_per_frame))

        # 방향 전환 감지: dx 부호 변화 횟수
        sign_changes = np.sum(np.abs(np.diff(np.sign(dx_per_frame))) > 0)

        # 궤적 곡률: 수평 이동 방향의 전반/후반 비교
        mid = len(dx_per_frame) // 2
        if mid > 0:
            dx_first_half = np.mean(dx_per_frame[:mid])
            dx_second_half = np.mean(dx_per_frame[mid:])
        else:
            dx_first_half = dx_second_half = 0.0

        # 판정 기준
        total_movement = np.sqrt(total_dx ** 2 + total_dy ** 2)

        if total_movement < 0.05:
            # 거의 이동 없음 → 주정차 or straight (접근 중)
            return "straight"

        horizontal_ratio = cumul_dx / (cumul_dx + cumul_dy + 1e-8)

        # U턴: 방향 반전 (수평 이동 큰데 sign change 많음)
        if sign_changes >= 3 and horizontal_ratio > 0.4:
            return "u_turn"

        # 직진: 수평 이동 적음
        if horizontal_ratio < 0.3:
            return "straight"

        # 차로변경: 수평 이동 있지만 일관된 방향, 곡률 없음
        if horizontal_ratio > 0.3 and abs(total_dx) > 0.08:
            # 전반/후반 수평 이동 방향이 같으면 차로변경
            if dx_first_half * dx_second_half > 0:
                # 같은 방향으로 계속 이동
                if abs(total_dx) < 0.25:
                    return "lane_change"

            # 전반/후반 방향이 다르면 회전
            if dx_first_half * dx_second_half < 0:
                # 곡선 이동 → 회전
                if total_dx < 0:
                    return "left_turn"
                else:
                    return "right_turn"

        # 큰 수평 이동 → 회전
        if abs(total_dx) >= 0.25:
            if total_dx < 0:
                return "left_turn"
            else:
                return "right_turn"

        # fallback
        if abs(total_dx) > 0.08:
            return "lane_change"

        return "straight"

    # ── 속도 변화 추정 ───────────────────────────────────────────────────

    def _estimate_speed_change(
        self,
        traj: List[TrajectoryPoint],
    ) -> Optional[float]:
        """B bbox 면적 변화율로 상대 접근 속도를 추정한다.

        양수 = 접근 (bbox 커짐), 음수 = 이탈 (bbox 작아짐).
        """
        if len(traj) < 4:
            return None

        areas = np.array([p.area for p in traj])

        # 전반/후반 면적 비교
        mid = len(areas) // 2
        early_area = np.mean(areas[:mid])
        late_area = np.mean(areas[mid:])

        if early_area < 1e-8:
            return None

        # 면적 변화율 (양수=접근)
        change_rate = (late_area - early_area) / early_area
        return round(float(change_rate), 4)

    # ── 충돌 지점 분류 ───────────────────────────────────────────────────

    def _classify_collision_point(
        self,
        a_traj: List[TrajectoryPoint],
        b_traj: List[TrajectoryPoint],
    ) -> str:
        """A/B의 마지막 위치 관계로 충돌 지점을 추정한다.

        - front: B가 A 정면 (cy 비슷, cx 비슷)
        - side: B가 A 옆 (cx 차이 큼)
        - rear: B가 A 뒤 (cy 차이 큼, B가 아래)
        """
        if not a_traj or not b_traj:
            return "unknown"

        # 마지막 몇 프레임의 위치
        n = min(3, len(a_traj), len(b_traj))
        a_late = a_traj[-n:]
        b_late = b_traj[-n:]

        a_cx = np.mean([p.cx for p in a_late])
        a_cy = np.mean([p.cy for p in a_late])
        b_cx = np.mean([p.cx for p in b_late])
        b_cy = np.mean([p.cy for p in b_late])

        dx = abs(b_cx - a_cx)
        dy = b_cy - a_cy  # 양수 = B가 아래 (카메라 기준 뒤쪽)

        if dx > 0.2:
            return "side"
        elif dy > 0.15:
            return "rear"
        else:
            return "front"
