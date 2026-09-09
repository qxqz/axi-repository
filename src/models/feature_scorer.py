"""CV Binary Feature 추출 → Hierarchy 기반 과실비율 예측 모듈.

블랙박스 영상에서 YOLOv8 + OpenCV로 binary feature를 추출하고,
hierarchy.json의 leaf node들과 매칭하여 과실비율(negligence_A/B)을 예측한다.

구현된 CV Feature:
    1. is_rear_end: 상대차가 전방 중앙에 있으면 추돌 (YOLOv8 bbox 위치)
    2. signal_color: 신호등 색상 감지 (OpenCV HSV)
    3. is_centerline_cross: 상대차가 화면 좌측에서 진입 = 중앙선 침범 가능성
    4. ego_motion_type: optical flow로 자차 움직임 추정

매핑 흐름:
    video → extract_features() → binary feature dict
    binary features + object_id + place_id → predict() → (negligence_A, negligence_B, confidence)
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# YOLOv8 차량 관련 COCO class id
VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck

# 신호등 HSV 범위 (OpenCV BGR→HSV 기준)
# 적색: 0~10, 170~180 / 황색: 15~35 / 녹색: 40~80
_HSV_RED_1 = ((0, 100, 100), (10, 255, 255))
_HSV_RED_2 = ((170, 100, 100), (180, 255, 255))
_HSV_YELLOW = ((15, 100, 100), (35, 255, 255))
_HSV_GREEN = ((40, 80, 80), (80, 255, 255))

# Feature별 leaf 키워드 매칭 가중치
FEATURE_RULES: List[Dict] = [
    # is_rear_end=True → 자차(A)가 추돌하는 경우(후행추돌) 또는 B가 추돌
    {"feature": "is_rear_end", "value": True, "actor": "A", "keywords": ["추돌"], "score": 1.0},
    {"feature": "is_rear_end", "value": True, "actor": "B", "keywords": ["추돌"], "score": 0.6},
    # signal_color=red → A 또는 B가 신호위반
    {"feature": "signal_color", "value": "red", "actor": "A",
     "keywords": ["적색신호", "신호위반"], "score": 1.0},
    {"feature": "signal_color", "value": "red", "actor": "B",
     "keywords": ["적색신호", "신호위반"], "score": 0.8},
    # signal_color=green → 신호를 지킨 쪽
    {"feature": "signal_color", "value": "green", "actor": "A",
     "keywords": ["녹색신호", "녹색"], "score": 0.5},
    # is_centerline_cross=True → A가 중앙선 침범(역주행)
    {"feature": "is_centerline_cross", "value": True, "actor": "A",
     "keywords": ["중앙선침범", "역주행", "반대차로"], "score": 0.9},
    {"feature": "is_centerline_cross", "value": True, "actor": "B",
     "keywords": ["중앙선침범", "역주행", "반대차로"], "score": 0.7},
    # ego_motion_type=lane_change → 자차(A)가 진로변경
    {"feature": "ego_motion_type", "value": "lane_change", "actor": "A",
     "keywords": ["진로변경", "차로변경", "끼어들기"], "score": 0.7},
    # ego_motion_type=straight → 직진
    {"feature": "ego_motion_type", "value": "straight", "actor": "A",
     "keywords": ["직진", "선행직진", "후행직진"], "score": 0.3},
]


class FeatureScorer:
    """CV Binary Feature → hierarchy leaf 매칭 → 과실비율 예측.

    Attributes:
        hierarchy: hierarchy.json 로드 결과.
        mapping: mapping.json 로드 결과.
        yolo_model: YOLOv8n 모델 (초기화 시 로드).
    """

    def __init__(
        self,
        hierarchy_path: str,
        mapping_path: str,
        yolo_model_name: str = "yolov8n.pt",
        conf_threshold: float = 0.35,
    ) -> None:
        """FeatureScorer를 초기화한다.

        Args:
            hierarchy_path: hierarchy.json 파일 경로.
            mapping_path: mapping.json 파일 경로.
            yolo_model_name: YOLOv8 모델 이름 (ultralytics).
            conf_threshold: YOLO 차량 감지 신뢰도 임계값.
        """
        self.conf_threshold = conf_threshold
        self.yolo_model = None

        with open(hierarchy_path, "r", encoding="utf-8") as f:
            self.hierarchy: Dict = json.load(f)
        with open(mapping_path, "r", encoding="utf-8") as f:
            self.mapping: Dict = json.load(f)

        # YOLOv8 초기화
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO(yolo_model_name)
            logger.info(f"YOLOv8 모델 로드 완료: {yolo_model_name}")
        except Exception as e:
            logger.warning(f"YOLOv8 로드 실패 (is_rear_end 비활성화): {e}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_features(self, video_path: str) -> Dict:
        """영상에서 binary feature를 추출한다.

        YOLO inference는 모든 프레임에 대해 배치로 한 번만 실행하여 속도를 최적화한다.

        Args:
            video_path: 입력 영상 파일 경로.

        Returns:
            {
                "is_rear_end": bool,
                "signal_color": "red"|"green"|"yellow"|"none",
                "is_centerline_cross": bool,
                "ego_motion_type": "straight"|"lane_change"|"turning"|"unknown",
            }
        """
        frames = self._sample_frames(video_path, n=10)
        if not frames:
            return self._default_features()

        # 640px 리사이즈 프레임: YOLO + 모든 CV 처리에 사용
        resized_frames = []
        for f in frames:
            h, w = f.shape[:2]
            new_w = 640
            new_h = int(h * new_w / w)
            resized_frames.append(cv2.resize(f, (new_w, new_h), interpolation=cv2.INTER_LINEAR))

        # YOLO 배치 inference (640px 기준): 한 번만 실행
        yolo_results = self._run_yolo_batch_resized(resized_frames)

        is_rear_end = self._detect_rear_end_from_results(frames, yolo_results)
        signal_color = self._detect_signal_color(resized_frames)
        is_centerline_cross = self._detect_centerline_cross_from_results(frames, yolo_results)
        ego_motion_type = self._detect_ego_motion(resized_frames)

        return {
            "is_rear_end": is_rear_end,
            "signal_color": signal_color,
            "is_centerline_cross": is_centerline_cross,
            "ego_motion_type": ego_motion_type,
        }

    def _detect_rear_end_cv(self, frames: List[np.ndarray]) -> bool:
        """OpenCV만으로 전방 차량 급접근(추돌) 여부를 판단한다.

        전반부 vs 후반부 프레임의 전방 중앙 ROI 내 밝기 변화(엣지 밀도)를
        비교하여 차량이 급격히 가까워지면 추돌로 판단한다.

        Args:
            frames: 640px 리사이즈 프레임 리스트.

        Returns:
            추돌 여부.
        """
        if len(frames) < 4:
            return False

        h, w = frames[0].shape[:2]
        roi_x1, roi_x2 = int(w * 0.25), int(w * 0.75)
        roi_y1, roi_y2 = int(h * 0.10), int(h * 0.65)

        def roi_edge_density(frame: np.ndarray) -> float:
            roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            return float(np.mean(edges))

        n = len(frames)
        early = [roi_edge_density(frames[i]) for i in range(n // 3)]
        late = [roi_edge_density(frames[i]) for i in range(n * 2 // 3, n)]

        early_mean = float(np.mean(early)) if early else 0.0
        late_mean = float(np.mean(late)) if late else 0.0

        # 후반부 엣지 밀도가 전반부의 1.8배 이상이면 차량 접근
        return late_mean > early_mean * 1.8 and late_mean > 5.0

    def _detect_centerline_cross_cv(self, frames: List[np.ndarray]) -> bool:
        """OpenCV만으로 중앙선 침범(역방향 차량) 여부를 판단한다.

        화면 왼쪽 상단 영역에서 움직이는 밝은 객체(차량)를 감지.
        프레임 간 차이로 움직임을 추출하여 역방향 진입을 탐지한다.

        Args:
            frames: 640px 리사이즈 프레임 리스트.

        Returns:
            중앙선 침범 가능성 여부.
        """
        if len(frames) < 3:
            return False

        h, w = frames[0].shape[:2]
        # 왼쪽 상단 ROI: x 0~50%, y 10~55%
        lx1, lx2 = 0, w // 2
        ly1, ly2 = int(h * 0.10), int(h * 0.55)

        motion_frames = 0
        target = frames[: len(frames) // 2 + 1]

        for i in range(1, len(target)):
            prev_gray = cv2.cvtColor(target[i - 1], cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(target[i], cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(
                prev_gray[ly1:ly2, lx1:lx2],
                curr_gray[ly1:ly2, lx1:lx2],
            )
            _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            motion_ratio = float(np.mean(thresh)) / 255.0
            if motion_ratio > 0.02:  # 2% 이상 픽셀 변화
                motion_frames += 1

        return motion_frames >= max(1, len(target) * 0.4)

    def _run_yolo_batch_resized(self, resized_frames: List[np.ndarray]) -> List:
        """이미 640px로 리사이즈된 프레임들로 YOLO 배치 inference를 실행한다.

        Args:
            resized_frames: 640px 너비로 리사이즈된 프레임 리스트.

        Returns:
            YOLO results 리스트 (640px 기준 bbox 좌표). YOLO 없으면 빈 리스트.
        """
        if self.yolo_model is None or not resized_frames:
            return []
        try:
            results = self.yolo_model(resized_frames, verbose=False, conf=self.conf_threshold)
            return results
        except Exception as e:
            logger.warning(f"YOLO 배치 추론 실패: {e}")
            return []

    def predict(
        self,
        features: Dict,
        object_id: int,
        place_id: int,
    ) -> Tuple[Optional[int], int, int, float]:
        """feature + object/place → 과실비율 예측.

        Args:
            features: extract_features() 반환값.
            object_id: 사고 객체 코드 (0~3).
            place_id: 사고 장소 코드 (0~14).

        Returns:
            (predicted_type, negligence_A, negligence_B, confidence) 튜플.
            예측 실패 시 (None, 50, 50, 0.0).
        """
        object_name = self.mapping.get("object", {}).get(str(object_id))
        place_name = self.mapping.get("place", {}).get(str(place_id))

        if not object_name or not place_name:
            logger.debug(f"알 수 없는 object_id={object_id} 또는 place_id={place_id}")
            return None, 50, 50, 0.0

        place_node = self.hierarchy.get(object_name, {}).get(place_name)
        if not place_node:
            logger.debug(f"hierarchy에 경로 없음: {object_name} > {place_name}")
            return None, 50, 50, 0.0

        best_leaf: Optional[Dict] = None
        best_score: float = -1.0

        for feature_node in place_node.values():
            if not isinstance(feature_node, dict):
                continue
            for leaf in feature_node.values():
                if not isinstance(leaf, dict) or "type" not in leaf:
                    continue
                score = self._score_leaf(leaf, features)
                if score > best_score:
                    best_score = score
                    best_leaf = leaf

        if best_leaf is None:
            return None, 50, 50, 0.0

        # 매칭된 feature가 아무것도 없으면 (score=0) → object+place 내 최빈 negligence 반환
        if best_score <= 0.0:
            modal_a, modal_b = self._modal_negligence(place_node)
            return None, modal_a, modal_b, 0.0

        negligence_a = int(best_leaf.get("negligence_A", 50))
        negligence_b = int(best_leaf.get("negligence_B", 50))
        predicted_type = int(best_leaf["type"])
        confidence = round(min(1.0, max(0.0, best_score / max(1.0, len(FEATURE_RULES)))), 4)

        return predicted_type, negligence_a, negligence_b, confidence

    # ------------------------------------------------------------------
    # CV Feature 추출
    # ------------------------------------------------------------------

    def _sample_frames(self, video_path: str, n: int = 10) -> List[np.ndarray]:
        """영상에서 균등 간격으로 n개 프레임을 샘플링한다.

        seek 기반 랜덤 접근 대신 연속 read로 필요한 프레임만 추출하여 I/O를 줄인다.
        프레임은 320px 너비로 리사이즈하여 이후 처리 속도를 높인다.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.warning(f"영상 열기 실패: {video_path}")
            return []

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return []

        target_indices = set(np.linspace(0, total - 1, min(n, total), dtype=int).tolist())
        frames = []
        idx = 0
        while idx < total and len(frames) < n:
            ret, frame = cap.read()
            if not ret:
                break
            if idx in target_indices:
                frames.append(frame)
            idx += 1
        cap.release()
        return frames

    def _detect_rear_end_from_results(self, frames: List[np.ndarray], yolo_results: List) -> bool:
        """YOLO 결과를 받아 전방 차량 bbox 크기 급증 여부로 추돌 판단한다.

        YOLO 입력이 640px로 리사이즈되었으므로, 비율 기반 ROI 계산은 동일하게 적용됨.

        Args:
            frames: 샘플링된 프레임 리스트 (원본 해상도).
            yolo_results: _run_yolo_batch() 반환값 (640px 기준 좌표).

        Returns:
            추돌(급접근) 여부.
        """
        if not yolo_results or len(frames) < 4:
            return False

        # YOLO 결과는 640px 기준 좌표
        yolo_w = 640
        orig_h, orig_w = frames[0].shape[:2]
        yolo_h = int(orig_h * yolo_w / orig_w)
        roi_x1, roi_x2 = int(yolo_w * 0.25), int(yolo_w * 0.75)
        roi_y1, roi_y2 = int(yolo_h * 0.10), int(yolo_h * 0.65)
        frame_area = float(yolo_w * yolo_h)

        def get_max_area(result) -> float:
            best = 0.0
            try:
                for box in result.boxes:
                    if int(box.cls[0]) not in VEHICLE_CLASSES:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    if roi_x1 <= cx <= roi_x2 and roi_y1 <= cy <= roi_y2:
                        best = max(best, float((x2 - x1) * (y2 - y1)))
            except Exception:
                pass
            return best

        n = len(yolo_results)
        early_max = max((get_max_area(yolo_results[i]) for i in range(n // 3)), default=0.0)
        late_max = max((get_max_area(yolo_results[i]) for i in range(n * 2 // 3, n)), default=0.0)

        return (
            late_max > early_max * 2.5
            and late_max > frame_area * 0.04
        )

    def _detect_signal_color(self, frames: List[np.ndarray]) -> str:
        """신호등 색상을 감지한다.

        프레임 상단 영역에서 HSV 색공간으로 신호등 색 픽셀 수를 집계하여
        가장 많이 감지된 색상을 반환한다.

        Args:
            frames: 샘플링된 프레임 리스트.

        Returns:
            "red" | "green" | "yellow" | "none"
        """
        color_votes = {"red": 0, "green": 0, "yellow": 0}

        # 충돌 전반부(진입 구간) 프레임에서 신호등 탐색
        target_frames = frames[: len(frames) // 2 + 1]

        for frame in target_frames:
            h, w = frame.shape[:2]
            # 신호등은 상단 40%, 좌우 중앙 20~80%에 주로 위치
            roi = frame[: int(h * 0.40), int(w * 0.20): int(w * 0.80)]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

            red_mask = (
                cv2.inRange(hsv, np.array(_HSV_RED_1[0]), np.array(_HSV_RED_1[1]))
                | cv2.inRange(hsv, np.array(_HSV_RED_2[0]), np.array(_HSV_RED_2[1]))
            )
            green_mask = cv2.inRange(
                hsv, np.array(_HSV_GREEN[0]), np.array(_HSV_GREEN[1])
            )
            yellow_mask = cv2.inRange(
                hsv, np.array(_HSV_YELLOW[0]), np.array(_HSV_YELLOW[1])
            )

            # 신호등 원형 blob 검증: contour 크기가 작고 원형에 가까워야 신호등
            # 픽셀 임계값을 높여 차량 후미등·간판 등 오탐 억제
            for color, mask in [("red", red_mask), ("green", green_mask), ("yellow", yellow_mask)]:
                if cv2.countNonZero(mask) < 200:
                    continue
                # contour 기반 원형 검증
                contours, _ = cv2.findContours(
                    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < 50:
                        continue
                    perimeter = cv2.arcLength(cnt, True)
                    if perimeter == 0:
                        continue
                    circularity = 4 * np.pi * area / (perimeter ** 2)
                    # 원형도 0.25 이상 + 면적 50~8000px
                    if circularity >= 0.25 and area <= 8000:
                        color_votes[color] += 1
                        break

        max_votes = max(color_votes.values())
        if max_votes < 2:  # 최소 2개 프레임에서 감지되어야 신뢰
            return "none"
        return max(color_votes, key=lambda k: color_votes[k])

    def _detect_centerline_cross_from_results(
        self, frames: List[np.ndarray], yolo_results: List
    ) -> bool:
        """YOLO 결과를 받아 화면 왼쪽 상단 차량 진입 여부로 중앙선 침범 판단.

        YOLO 입력이 640px로 리사이즈되었으므로 bbox 좌표는 640px 기준.

        Args:
            frames: 샘플링된 프레임 리스트 (원본 해상도).
            yolo_results: _run_yolo_batch() 반환값 (640px 기준 좌표).

        Returns:
            중앙선 침범 가능성 여부.
        """
        if not yolo_results or not frames:
            return False

        yolo_w = 640
        orig_h, orig_w = frames[0].shape[:2]
        yolo_h = int(orig_h * yolo_w / orig_w)
        center_x = yolo_w // 2
        h = yolo_h
        left_detections = 0
        # 전반부 프레임만 사용
        target_results = yolo_results[: len(yolo_results) // 2 + 1]

        for result in target_results:
            try:
                for box in result.boxes:
                    if int(box.cls[0]) not in VEHICLE_CLASSES:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    if cx < center_x and cy < int(h * 0.5):
                        left_detections += 1
                        break
            except Exception:
                continue

        return left_detections >= max(1, len(target_results) * 0.3)

    def _detect_ego_motion(self, frames: List[np.ndarray]) -> str:
        """Sparse optical flow(Lucas-Kanade)로 자차 움직임을 추정한다.

        Dense flow 대신 corner point tracking으로 수평 이동 편향을 빠르게 계산.

        Args:
            frames: 샘플링된 프레임 리스트.

        Returns:
            "straight" | "lane_change" | "turning" | "unknown"
        """
        if len(frames) < 3:
            return "unknown"

        lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )
        feature_params = dict(maxCorners=50, qualityLevel=0.3, minDistance=7, blockSize=7)

        gray_prev = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
        p0 = cv2.goodFeaturesToTrack(gray_prev, mask=None, **feature_params)
        if p0 is None or len(p0) < 5:
            return "unknown"

        h_diffs = []
        for frame in frames[1:]:
            gray_curr = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            try:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_curr, p0, None, **lk_params)
                if p1 is None:
                    break
                good_old = p0[st == 1]
                good_new = p1[st == 1]
                if len(good_old) < 3:
                    break
                dx = float(np.mean(good_new[:, 0] - good_old[:, 0]))
                h_diffs.append(dx)
                gray_prev = gray_curr
                p0 = good_new.reshape(-1, 1, 2)
            except Exception:
                break

        if not h_diffs:
            return "unknown"

        mean_h = float(np.mean(h_diffs))
        if abs(mean_h) < 2.0:
            return "straight"
        elif abs(mean_h) < 6.0:
            return "lane_change"
        else:
            return "turning"

    # ------------------------------------------------------------------
    # Leaf 매칭 스코어링
    # ------------------------------------------------------------------

    def _score_leaf(self, leaf: Dict, features: Dict) -> float:
        """feature dict와 leaf A/B 텍스트를 비교해 매칭 점수를 계산한다.

        FEATURE_RULES에 정의된 각 규칙을 순회하며,
        feature 값이 일치하고 leaf 텍스트에 키워드가 포함되면 점수를 누적한다.

        Args:
            leaf: hierarchy leaf node dict (A, B, type, negligence_A/B 포함).
            features: extract_features() 반환 dict.

        Returns:
            누적 매칭 점수.
        """
        score = 0.0
        leaf_a = leaf.get("A", "")
        leaf_b = leaf.get("B", "")

        for rule in FEATURE_RULES:
            feat_val = features.get(rule["feature"])
            if feat_val != rule["value"]:
                continue

            target_text = leaf_a if rule["actor"] == "A" else leaf_b
            if any(kw in target_text for kw in rule["keywords"]):
                score += rule["score"]

        return score

    @staticmethod
    def _modal_negligence(place_node: Dict) -> Tuple[int, int]:
        """place_node 내 모든 leaf의 negligence_A 최빈값을 반환한다.

        feature 매칭 실패 시 50/50 대신 해당 object+place 분포 기반으로 예측.

        Args:
            place_node: hierarchy의 {feature: {leaf_key: leaf_dict}} 노드.

        Returns:
            (modal_negligence_A, modal_negligence_B) 튜플.
        """
        from collections import Counter
        counts: Counter = Counter()
        for feature_node in place_node.values():
            if not isinstance(feature_node, dict):
                continue
            for leaf in feature_node.values():
                if isinstance(leaf, dict) and "negligence_A" in leaf:
                    counts[int(leaf["negligence_A"])] += 1
        if not counts:
            return 50, 50
        modal_a = counts.most_common(1)[0][0]
        return modal_a, 100 - modal_a

    @staticmethod
    def _default_features() -> Dict:
        """영상 로드 실패 시 반환할 기본 feature dict."""
        return {
            "is_rear_end": False,
            "signal_color": "none",
            "is_centerline_cross": False,
            "ego_motion_type": "unknown",
        }
