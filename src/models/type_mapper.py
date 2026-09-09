"""구조화 JSON을 사고 유형 코드에 매핑하는 모듈.

hierarchy.json과 mapping.json을 기반으로 VLM이 추출한 구조화 정보를
434개 사고 유형 코드(type int)에 매핑한다.

매핑 흐름:
    object_id(int) → mapping["object"] → 한국어 이름
    place_id(int)  → mapping["place"]  → 한국어 이름
    hierarchy[object명][place명] 탐색 → 모든 leaf node의 A/B 텍스트와
    structured_info의 actor_a/b 행동 비교 → 유사도 최고 leaf 선택 → type(int) 반환
"""

import json
import logging
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class AccidentTypeMapper:
    """구조화 JSON → traffic_accident_type 코드(int) 매핑.

    hierarchy.json의 모든 leaf node를 탐색하여
    VLM 추출 actor_a/b 행동과 텍스트 유사도가 가장 높은 사고 유형을 반환한다.

    Attributes:
        mapping: {object/place/feature/a_progress/b_progress: {숫자: 한국어}} 딕셔너리.
        hierarchy: {object명: {place명: {feature명: {leaf_key: {type, A, B, ...}}}}} 딕셔너리.
        training_types: 훈련 데이터에 포함된 type 코드(int) 세트.
        total_types: hierarchy에서 수집한 전체 type 수.
    """

    def __init__(
        self,
        mapping_path: str,
        hierarchy_path: str,
        training_dataset: Optional[list] = None,
    ) -> None:
        """AccidentTypeMapper를 초기화한다.

        Args:
            mapping_path: mapping.json 파일 경로.
            hierarchy_path: hierarchy.json 파일 경로.
            training_dataset: AccidentSample 객체 또는 dict 리스트 (선택).
        """
        self.mapping: Dict = {}
        self.hierarchy: Dict = {}
        self.training_types: Set[int] = set()
        self.total_types: int = 0

        # mapping.json 로드
        try:
            with open(mapping_path, "r", encoding="utf-8") as f:
                self.mapping = json.load(f)
        except Exception as e:
            logger.error(f"mapping.json 로드 실패: {e}")

        # hierarchy.json 로드
        try:
            with open(hierarchy_path, "r", encoding="utf-8") as f:
                self.hierarchy = json.load(f)
            # 전체 type 개수 집계
            self.total_types = self._count_total_types()
        except Exception as e:
            logger.error(f"hierarchy.json 로드 실패: {e}")

        # 훈련 데이터에 포함된 type 코드 파악
        if training_dataset:
            for sample in training_dataset:
                code = self._extract_gt_type(sample)
                if code is not None:
                    self.training_types.add(code)

    def _count_total_types(self) -> int:
        """hierarchy에서 고유 type 개수를 센다."""
        types: Set[int] = set()
        for obj in self.hierarchy.values():
            for place in obj.values():
                for feature in place.values():
                    for leaf in feature.values():
                        if isinstance(leaf, dict) and "type" in leaf:
                            types.add(leaf["type"])
        return len(types)

    @staticmethod
    def _extract_gt_type(sample) -> Optional[int]:
        """AccidentSample 또는 dict에서 GT type 정수를 추출한다."""
        if hasattr(sample, "video_label"):
            val = sample.video_label.get("video", {}).get("traffic_accident_type")
        else:
            val = sample.get("traffic_accident_type") or sample.get("accident_type")
        if val is not None:
            try:
                return int(val)
            except (ValueError, TypeError):
                return None
        return None

    def map_to_code(
        self,
        structured_info: Optional[dict],
        object_id: int,
        place_id: int,
        priority: Optional[str] = None,
    ) -> Tuple[Optional[int], float]:
        """구조화 JSON → 가장 유사한 사고 유형 type(int).

        Args:
            structured_info: iFinderExtractor가 추출한 dict.
                             None이어도 priority가 있으면 탐색 진행.
            object_id: AIHUB 라벨의 accident_object 숫자 코드.
            place_id: AIHUB 라벨의 accident_place 숫자 코드.
            priority: 선/후진입 판단 결과. "A"이면 자차가 선진입,
                      "B"이면 상대방이 선진입, None이면 미사용.

        Returns:
            (predicted_type, confidence) 튜플.
            예측 실패 시 (None, 0.0).
        """
        if not structured_info and priority is None:
            return None, 0.0

        # 숫자 → 한국어 변환
        object_name = self.mapping.get("object", {}).get(str(object_id))
        place_name = self.mapping.get("place", {}).get(str(place_id))

        if not object_name or not place_name:
            logger.debug(f"알 수 없는 object_id={object_id} 또는 place_id={place_id}")
            return None, 0.0

        # hierarchy에서 해당 object/place 노드 접근
        place_node = self.hierarchy.get(object_name, {}).get(place_name)
        if not place_node:
            logger.debug(f"hierarchy에 경로 없음: {object_name} > {place_name}")
            return None, 0.0

        # actor_a/b 행동 텍스트 추출 (structured_info 없으면 빈 문자열)
        action_a = self._get_action_text(structured_info or {}, "actor_a")
        action_b = self._get_action_text(structured_info or {}, "actor_b")

        # 모든 leaf node 탐색 → 최고 점수 선택
        best_type: Optional[int] = None
        best_score: float = -1.0

        for feature_node in place_node.values():
            if not isinstance(feature_node, dict):
                continue
            for leaf in feature_node.values():
                if not isinstance(leaf, dict) or "type" not in leaf:
                    continue

                leaf_a = leaf.get("A", "")
                leaf_b = leaf.get("B", "")

                # priority 보너스: 선/후진입 정보가 있으면 일치하는 leaf에 가산점
                priority_bonus = 0.0
                if priority == "A":
                    # 자차(A)가 선진입 → leaf_A에 "선진입", leaf_B에 "후진입" 포함 선호
                    if "선진입" in leaf_a and "후진입" in leaf_b:
                        priority_bonus = 0.5
                    elif "후진입" in leaf_a and "선진입" in leaf_b:
                        priority_bonus = -0.3  # 역방향 페널티
                elif priority == "B":
                    # 상대방(B)가 선진입 → leaf_B에 "선진입", leaf_A에 "후진입" 포함 선호
                    if "선진입" in leaf_b and "후진입" in leaf_a:
                        priority_bonus = 0.5
                    elif "후진입" in leaf_b and "선진입" in leaf_a:
                        priority_bonus = -0.3

                sim_score = self._similarity_score(action_a, action_b, leaf_a, leaf_b)
                score = sim_score + priority_bonus

                if score > best_score:
                    best_score = score
                    best_type = leaf["type"]

        if best_type is None:
            return None, 0.0

        # 신뢰도 계산
        completeness = self._completeness(structured_info or {})
        priority_weight = 0.4 if priority in ("A", "B") else 0.0
        sim_weight = 0.7 - priority_weight * 0.3
        confidence = round(
            min(1.0, max(0.0, best_score)) * sim_weight
            + completeness * 0.3
            + priority_weight,
            4,
        )
        return best_type, confidence

    @staticmethod
    def _get_action_text(structured_info: dict, actor_key: str) -> str:
        """structured_info에서 actor의 행동 텍스트를 조합해 반환한다.

        direction, signal, speed 등 모든 값을 이어붙여 비교 텍스트를 만든다.

        Args:
            structured_info: VLM 추출 dict.
            actor_key: "actor_a" 또는 "actor_b".

        Returns:
            행동 텍스트 (불명 필드 제외).
        """
        actor = structured_info.get(actor_key, {})
        if not isinstance(actor, dict):
            return ""
        parts = [
            v for v in actor.values()
            if isinstance(v, str) and v not in ("불명", "unknown", "")
        ]
        return "".join(parts)

    @staticmethod
    def _similarity_score(
        action_a: str, action_b: str,
        leaf_a: str, leaf_b: str,
    ) -> float:
        """두 행동 쌍의 문자 겹침 기반 유사도를 반환한다.

        한글 특성상 어절 단위보다 문자 단위 겹침이 효과적.
        A↔A, B↔B 방향과 A↔B, B↔A 방향 모두 계산해 최댓값을 취한다.

        Args:
            action_a: VLM 추출 actor_a 행동 텍스트.
            action_b: VLM 추출 actor_b 행동 텍스트.
            leaf_a: hierarchy leaf의 A 텍스트.
            leaf_b: hierarchy leaf의 B 텍스트.

        Returns:
            유사도 점수 (0.0~1.0).
        """
        def char_overlap(s1: str, s2: str) -> float:
            if not s1 or not s2:
                return 0.0
            set1, set2 = set(s1), set(s2)
            return len(set1 & set2) / max(len(set1), len(set2))

        # 정방향: actor_a ↔ leaf_A, actor_b ↔ leaf_B
        forward = (char_overlap(action_a, leaf_a) + char_overlap(action_b, leaf_b)) / 2
        # 역방향: actor_a ↔ leaf_B, actor_b ↔ leaf_A (A/B가 바뀐 경우 대비)
        reverse = (char_overlap(action_a, leaf_b) + char_overlap(action_b, leaf_a)) / 2
        return max(forward, reverse)

    @staticmethod
    def _completeness(structured_info: dict) -> float:
        """structured_info에서 불명이 아닌 필드 비율을 반환한다."""
        total = known = 0
        for actor_key in ("actor_a", "actor_b"):
            actor = structured_info.get(actor_key, {})
            if isinstance(actor, dict):
                for v in actor.values():
                    if isinstance(v, str):
                        total += 1
                        if v not in ("불명", "unknown", ""):
                            known += 1
        return known / total if total > 0 else 0.5

    def get_zero_shot_types(self) -> Set[int]:
        """훈련 데이터에 없는 type 코드 세트를 반환한다."""
        all_types: Set[int] = set()
        for obj in self.hierarchy.values():
            for place in obj.values():
                for feature in place.values():
                    for leaf in feature.values():
                        if isinstance(leaf, dict) and "type" in leaf:
                            all_types.add(leaf["type"])
        return all_types - self.training_types


def evaluate_predictions(predictions: List[dict]) -> dict:
    """사고 유형 분류 성능을 평가한다.

    각 prediction 항목에 gt_accident_type이 포함되어 있어야 한다.
    dataset 인덱스와 predictions 인덱스 불일치 문제를 방지하기 위해
    predictions 내부의 GT를 직접 사용한다.

    Args:
        predictions: map_to_code 결과가 포함된 dict 리스트.
                     각 항목: {
                         "predicted_code": int|None,
                         "parse_success": bool,
                         "gt_accident_type": int|str|None,
                         ...
                     }

    Returns:
        {
            "overall_accuracy": float,
            "total": int,
            "parse_success_rate": float,
            "per_class_f1": {type(int): f1, ...},
            "per_class_support": {type(int): count, ...},
            "zero_shot_f1": float,
        }
    """
    parse_successes = [p.get("parse_success", False) for p in predictions]
    parse_success_rate = (
        sum(parse_successes) / len(parse_successes) if parse_successes else 0.0
    )

    valid_preds: List[int] = []
    valid_gts: List[int] = []
    for pred in predictions:
        p_code = pred.get("predicted_code")
        gt_raw = pred.get("gt_accident_type")
        if p_code is not None and gt_raw is not None:
            try:
                valid_preds.append(int(p_code))
                valid_gts.append(int(gt_raw))
            except (ValueError, TypeError):
                continue

    if not valid_preds:
        return {
            "overall_accuracy": 0.0,
            "total": len(predictions),
            "parse_success_rate": parse_success_rate,
            "per_class_f1": {},
            "per_class_support": {},
            "zero_shot_f1": 0.0,
        }

    overall_accuracy = sum(
        p == g for p, g in zip(valid_preds, valid_gts)
    ) / len(valid_preds)

    # per-class F1 (sklearn 없이 직접 계산)
    per_class_support: Dict[int, int] = defaultdict(int)
    per_class_tp: Dict[int, int] = defaultdict(int)
    per_class_fp: Dict[int, int] = defaultdict(int)
    per_class_fn: Dict[int, int] = defaultdict(int)

    for p, g in zip(valid_preds, valid_gts):
        per_class_support[g] += 1
        if p == g:
            per_class_tp[p] += 1
        else:
            per_class_fp[p] += 1
            per_class_fn[g] += 1

    per_class_f1: Dict[int, float] = {}
    for code in per_class_support:
        tp = per_class_tp[code]
        fp = per_class_fp[code]
        fn = per_class_fn[code]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_class_f1[code] = round(f1, 4)

    # zero-shot F1: 훈련 데이터에 없는 GT type만 계산
    # (gt_labels 기반 training_types는 여기서 추정 불가 → 외부 주입 필요시 확장)
    zero_shot_f1 = 0.0

    return {
        "overall_accuracy": round(overall_accuracy, 4),
        "total": len(predictions),
        "valid_predictions": len(valid_preds),
        "parse_success_rate": round(parse_success_rate, 4),
        "per_class_f1": per_class_f1,
        "per_class_support": dict(per_class_support),
        "zero_shot_f1": zero_shot_f1,
    }
