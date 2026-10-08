"""Phase 18/21: Fact 추출 오케스트레이터.

FeatureScorer + PriorityDetector + ObjectTracker를 통합하여 FactBundle을 생성한다.

사용법:
    extractor = FactExtractor(yolo_model_path="yolov8n.pt")
    fact_bundle = extractor.extract(video_path, place_id=2, image_labels=labels)
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

from src.models.feature_scorer import FeatureScorer
from src.models.object_tracker import ObjectTracker
from src.models.priority_detector import PriorityDetector
from src.models.rule_engine import FactBundle

logger = logging.getLogger(__name__)


class FactExtractor:
    """영상에서 모든 fact를 추출하여 FactBundle로 반환.

    Args:
        yolo_model_path: YOLOv8 모델 경로 (FeatureScorer, PriorityDetector 공용).
        use_priority: PriorityDetector 사용 여부 (교차로만 의미 있음).
    """

    # 교차로 place_id (PriorityDetector 적용 대상)
    INTERSECTION_PLACE_IDS = {1, 2, 3, 6}

    def __init__(
        self,
        hierarchy_path: str = "configs/hierarchy.json",
        mapping_path: str = "configs/mapping.json",
        yolo_model_name: str = "yolov8n.pt",
        use_priority: bool = True,
        use_object_tracker: bool = True,
    ) -> None:
        self.feature_scorer = FeatureScorer(
            hierarchy_path=hierarchy_path,
            mapping_path=mapping_path,
            yolo_model_name=yolo_model_name,
        )
        self.use_priority = use_priority
        self._priority_detector: Optional[PriorityDetector] = None
        if use_priority:
            self._priority_detector = PriorityDetector(
                model_name=yolo_model_name,
            )
        self.use_object_tracker = use_object_tracker
        self._object_tracker: Optional[ObjectTracker] = None
        if use_object_tracker:
            self._object_tracker = ObjectTracker()

    def extract(
        self,
        video_path: str,
        place_id: Optional[int] = None,
        image_labels: Optional[List[Dict]] = None,
    ) -> FactBundle:
        """영상에서 fact를 추출하여 FactBundle을 반환한다.

        Args:
            video_path: 입력 영상 경로.
            place_id: 사고 장소 코드 (교차로 여부 판단용).
            image_labels: 프레임별 이미지 라벨 리스트 (GT bbox 기반 tracking용).

        Returns:
            FactBundle 객체.
        """
        if not Path(video_path).exists():
            logger.warning(f"영상 파일 없음: {video_path}")
            return FactBundle()

        # Tier 1: FeatureScorer (기존 4개 CV feature)
        cv_features = self.feature_scorer.extract_features(video_path)
        logger.info(f"CV features: {cv_features}")

        # ego_motion_type → ego_motion으로 이름 통일
        ego_motion = cv_features.get("ego_motion_type", "unknown")

        bundle = FactBundle(
            signal_color=cv_features.get("signal_color", "none"),
            is_rear_end=cv_features.get("is_rear_end", False),
            is_centerline_cross=cv_features.get("is_centerline_cross", False),
            ego_motion=ego_motion,
        )

        # Tier 1: PriorityDetector (교차로 한정)
        is_intersection = place_id is not None and place_id in self.INTERSECTION_PLACE_IDS
        if is_intersection and self._priority_detector:
            priority_result = self._priority_detector.detect_priority(video_path)
            bundle.set("priority", priority_result.get("priority", "unknown"))
            logger.info(f"Priority: {priority_result.get('priority')}")

        # Step 2: ObjectTracker (GT bbox 기반)
        if image_labels and self._object_tracker:
            tracker_result = self._object_tracker.track_from_labels(image_labels)

            if tracker_result.opponent_direction != "unknown":
                bundle.set("opponent_direction", tracker_result.opponent_direction)
            if tracker_result.opponent_motion != "unknown":
                bundle.set("opponent_motion", tracker_result.opponent_motion)
            if tracker_result.collision_point != "unknown":
                bundle.set("collision_point", tracker_result.collision_point)
            if tracker_result.relative_speed_change is not None:
                bundle.set("relative_speed_change", tracker_result.relative_speed_change)

            # ego_motion 6분류 개선: refined 결과로 overwrite
            if tracker_result.ego_motion_refined != "unknown":
                bundle.set("ego_motion", tracker_result.ego_motion_refined)

        return bundle
