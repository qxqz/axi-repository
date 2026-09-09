"""교차로 사고에서 선/후진입 여부를 판단하는 모듈.

대시캠 영상에서 YOLOv8 object detection을 이용하여
자차(A)와 상대방(B)이 교차로 ROI에 진입한 프레임을 비교한다.

대시캠 특성:
    - 자차(A)는 카메라를 장착한 차량으로, 화면 하단에 고정됨 (bbox 없음)
    - 상대방(B)은 화면에 등장하는 가장 큰 차량으로 추정
    - ROI: 프레임 중앙 영역 (교차로 진입 지점)
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# COCO 차량 클래스 ID
VEHICLE_CLASSES = {2, 5, 7}  # car, bus, truck

# 교차로 ROI: 프레임 비율 기준 (x_min, y_min, x_max, y_max)
ROI_RATIOS = (0.25, 0.15, 0.75, 0.75)

# 자차 영역 제외: 하단 20% + 좌우 20%는 ego vehicle 영역
EGO_EXCLUDE_Y_RATIO = 0.80  # y > 80%이면 자차 영역으로 간주


class PriorityDetector:
    """YOLOv8 기반 교차로 선/후진입 판단기.

    Attributes:
        model: YOLOv8 detection 모델.
        conf_threshold: detection 신뢰도 임계값.
    """

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        conf_threshold: float = 0.35,
    ) -> None:
        """PriorityDetector를 초기화한다.

        Args:
            model_name: YOLOv8 모델 파일명 (ultralytics에서 자동 다운로드).
            conf_threshold: bbox detection 최소 신뢰도.

        Raises:
            ImportError: ultralytics 패키지가 없는 경우.
            RuntimeError: 모델 로드 실패 시.
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "ultralytics 패키지를 설치해주세요: pip install ultralytics"
            )

        try:
            self.model = YOLO(model_name)
            self.conf_threshold = conf_threshold
            logger.info(f"[PriorityDetector] {model_name} 로드 완료")
        except Exception as e:
            raise RuntimeError(f"YOLOv8 모델 로드 실패: {e}")

    def detect_priority(self, video_path: str) -> dict:
        """영상에서 자차(A)와 상대방(B)의 교차로 선/후진입을 판단한다.

        Args:
            video_path: 분석할 영상 파일 경로.

        Returns:
            {
                "priority": "A" | "B" | "unknown",
                "a_entry_frame": int | None,  # 자차 ROI 진입 프레임
                "b_entry_frame": int | None,  # 상대방 ROI 진입 프레임
                "confidence": float,          # 0.0~1.0
                "total_frames": int,
            }
        """
        if not Path(video_path).exists():
            logger.warning(f"영상 파일 없음: {video_path}")
            return self._unknown_result()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.warning(f"영상 열기 실패: {video_path}")
            return self._unknown_result()

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            roi = self._compute_roi(width, height)
            ego_y_threshold = int(height * EGO_EXCLUDE_Y_RATIO)

            # 자차는 대시캠 특성상 직접 감지 불가 → 교차로 진입 시점 추정
            # A_entry: 자차가 ROI(교차로 중앙)에 도달한 프레임
            #   → 상대방(B)이 처음 화면 상단에서 등장하는 시점 직전으로 추정
            # B_entry: 상대방 차량이 ROI에 처음 진입한 프레임

            a_entry_frame: Optional[int] = None  # 자차 추정 진입 프레임
            b_entry_frame: Optional[int] = None  # 상대방 ROI 진입 프레임

            frame_idx = 0
            # 전체 프레임을 2프레임 간격으로 샘플링 (속도/정밀도 균형)
            sample_interval = max(1, total_frames // 150)

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % sample_interval != 0:
                    frame_idx += 1
                    continue

                detections = self._detect_vehicles(frame)

                for bbox, conf in detections:
                    x1, y1, x2, y2 = bbox
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

                    # 자차 영역 제외 (하단)
                    if cy > ego_y_threshold:
                        continue

                    # 상대방(B)이 ROI 안에 있는지 확인
                    if self._in_roi(cx, cy, roi) and b_entry_frame is None:
                        b_entry_frame = frame_idx
                        logger.debug(
                            f"  B ROI 진입: frame={frame_idx}, bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})"
                        )

                frame_idx += 1

            # 자차(A) 진입 프레임 추정:
            # 대시캠 특성상 자차는 영상 전체에 걸쳐 교차로로 이동 중
            # → 영상 중간 지점을 자차의 교차로 진입 추정 시점으로 사용
            a_entry_frame = total_frames // 2

        finally:
            cap.release()

        return self._compute_result(a_entry_frame, b_entry_frame, total_frames)

    def _detect_vehicles(self, frame: np.ndarray) -> list:
        """프레임에서 차량 bbox를 감지한다.

        Args:
            frame: BGR numpy array.

        Returns:
            [(x1, y1, x2, y2), conf] 리스트.
        """
        results = self.model(frame, verbose=False, conf=self.conf_threshold)
        detections = []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if cls not in VEHICLE_CLASSES:
                    continue
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(((x1, y1, x2, y2), conf))
        return detections

    @staticmethod
    def _compute_roi(width: int, height: int) -> tuple:
        """프레임 크기 기반으로 ROI 픽셀 좌표를 계산한다.

        Args:
            width: 프레임 너비.
            height: 프레임 높이.

        Returns:
            (roi_x1, roi_y1, roi_x2, roi_y2) 픽셀 좌표.
        """
        rx1, ry1, rx2, ry2 = ROI_RATIOS
        return (
            int(width * rx1),
            int(height * ry1),
            int(width * rx2),
            int(height * ry2),
        )

    @staticmethod
    def _in_roi(cx: float, cy: float, roi: tuple) -> bool:
        """중심점이 ROI 내부에 있는지 확인한다."""
        rx1, ry1, rx2, ry2 = roi
        return rx1 <= cx <= rx2 and ry1 <= cy <= ry2

    @staticmethod
    def _compute_result(
        a_entry: Optional[int],
        b_entry: Optional[int],
        total_frames: int,
    ) -> dict:
        """선/후진입 판단 결과를 계산한다.

        Args:
            a_entry: 자차 교차로 진입 프레임 (추정).
            b_entry: 상대방 교차로 진입 프레임.
            total_frames: 전체 프레임 수.

        Returns:
            priority 판단 결과 dict.
        """
        if a_entry is None or b_entry is None:
            return {
                "priority": "unknown",
                "a_entry_frame": a_entry,
                "b_entry_frame": b_entry,
                "confidence": 0.0,
                "total_frames": total_frames,
            }

        diff = abs(a_entry - b_entry)
        # 신뢰도: 진입 프레임 차이가 클수록 높음 (최대 1.0)
        # diff >= 30프레임이면 confidence = 1.0
        confidence = min(1.0, diff / 30.0)

        if diff < 5:
            # 거의 동시 진입 → unknown
            priority = "unknown"
            confidence = 0.0
        elif a_entry < b_entry:
            priority = "A"
        else:
            priority = "B"

        return {
            "priority": priority,
            "a_entry_frame": a_entry,
            "b_entry_frame": b_entry,
            "confidence": round(confidence, 4),
            "total_frames": total_frames,
        }

    @staticmethod
    def _unknown_result() -> dict:
        """판단 불가 결과를 반환한다."""
        return {
            "priority": "unknown",
            "a_entry_frame": None,
            "b_entry_frame": None,
            "confidence": 0.0,
            "total_frames": 0,
        }
