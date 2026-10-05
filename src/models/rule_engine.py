"""Phase 18: Fact 기반 규칙 엔진.

영상에서 추출한 fact들을 받아 hierarchy.json의 leaf와 매칭하여
과실비율을 예측한다. 기존 ProgressMatcher._score_leaf_by_cv()를
체계적인 규칙 테이블(configs/rules.json)로 확장한 구조.

파이프라인:
    FactBundle → 파생 fact 추론 → leaf 스코어링 → 과실비율 반환
"""

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class FactBundle:
    """영상에서 추출한 관찰 사실들의 모음.

    Attributes:
        facts: fact 이름 → 값 딕셔너리.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.facts: Dict[str, Any] = {}
        for k, v in kwargs.items():
            self.facts[k] = v

    def get(self, key: str, default: Any = None) -> Any:
        return self.facts.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.facts[key] = value

    def has(self, key: str) -> bool:
        return key in self.facts and self.facts[key] is not None

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.facts)

    def __repr__(self) -> str:
        items = ", ".join(f"{k}={v}" for k, v in self.facts.items())
        return f"FactBundle({items})"


class RuleEngine:
    """Fact 기반 규칙 엔진. hierarchy leaf를 스코어링하여 과실비율 예측.

    Args:
        hierarchy_path: hierarchy.json 경로.
        mapping_path: mapping.json 경로.
        rules_path: rules.json 경로.
    """

    def __init__(
        self,
        hierarchy_path: str,
        mapping_path: str,
        rules_path: str,
    ) -> None:
        with open(hierarchy_path, "r", encoding="utf-8") as f:
            self.hierarchy: Dict = json.load(f)
        with open(mapping_path, "r", encoding="utf-8") as f:
            self.mapping: Dict = json.load(f)
        with open(rules_path, "r", encoding="utf-8") as f:
            self.rules_config: Dict = json.load(f)

        self.object_map: Dict[int, str] = {
            int(k): v for k, v in self.mapping.get("object", {}).items()
        }
        self.place_map: Dict[int, str] = {
            int(k): v for k, v in self.mapping.get("place", {}).items()
        }

        self.intersection_place_ids: set = set(
            self.rules_config.get("intersection_place_ids", [])
        )
        self.signal_inference: Dict[str, str] = self.rules_config.get(
            "signal_inference", {}
        )
        self.fact_rules: List[Dict] = self.rules_config.get("fact_rules", [])
        self.derived_facts_config: List[Dict] = self.rules_config.get(
            "derived_facts", []
        )

        # hierarchy leaf 사전 파싱
        self.leaves: List[Dict] = self._parse_leaves()
        logger.info(f"RuleEngine 초기화: leaf {len(self.leaves)}개, 규칙 {len(self.fact_rules)}개")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def infer(
        self,
        fact_bundle: FactBundle,
        object_id: int,
        place_id: int,
        ego_is_a: bool = True,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """FactBundle로부터 leaf를 매칭하여 과실비율을 추론한다.

        Args:
            fact_bundle: 영상에서 추출한 fact 모음.
            object_id: 사고 객체 코드 (0=차대차, ...).
            place_id: 사고 장소 코드 (0~14).
            ego_is_a: 촬영자가 A(True) 또는 B(False).
            top_k: 상위 K개 후보 반환.

        Returns:
            {
                "predicted_type": int | None,
                "negligence_A": int,
                "negligence_B": int,
                "confidence": float,
                "top_k": [(type, neg_A, neg_B, score), ...],
                "unresolved_facts": [str, ...],
                "derived_facts": {str: Any, ...},
            }
        """
        object_name = self.object_map.get(object_id)
        place_name = self.place_map.get(place_id)
        if not object_name or not place_name:
            return self._empty_result()

        # 후보 leaf 필터링
        candidates = [
            leaf for leaf in self.leaves
            if leaf["object"] == object_name and leaf["place"] == place_name
        ]
        if not candidates:
            return self._empty_result()

        is_intersection = place_id in self.intersection_place_ids

        # 파생 fact 추론
        derived = self._derive_facts(fact_bundle, is_intersection)
        for k, v in derived.items():
            if not fact_bundle.has(k):
                fact_bundle.set(k, v)

        # 각 leaf 스코어링
        scored = []
        for leaf in candidates:
            score = self._score_leaf(leaf, fact_bundle, ego_is_a, is_intersection)
            scored.append((score, leaf))

        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_leaf = scored[0]

        # 결과 구성
        if best_score <= 0.0:
            neg_a, neg_b = self._modal_negligence(candidates)
            return {
                "predicted_type": None,
                "negligence_A": neg_a,
                "negligence_B": neg_b,
                "confidence": 0.0,
                "top_k": self._format_top_k(scored[:top_k]),
                "unresolved_facts": self._find_unresolved(
                    fact_bundle, is_intersection
                ),
                "derived_facts": derived,
            }

        # confidence: 최대 가능 점수 대비 정규화
        max_possible = self._estimate_max_score(fact_bundle)
        confidence = round(min(1.0, best_score / max(max_possible, 1.0)), 4)

        # 2위와의 점수 차이로 ambiguity 체크
        if len(scored) >= 2:
            second_score = scored[1][0]
            if best_score > 0 and (best_score - second_score) / best_score < 0.1:
                confidence *= 0.7  # 1, 2위 차이가 10% 미만이면 신뢰도 감소

        return {
            "predicted_type": int(best_leaf["type"]),
            "negligence_A": int(best_leaf["negligence_A"]),
            "negligence_B": int(best_leaf["negligence_B"]),
            "confidence": round(confidence, 4),
            "top_k": self._format_top_k(scored[:top_k]),
            "unresolved_facts": self._find_unresolved(
                fact_bundle, is_intersection
            ),
            "derived_facts": derived,
        }

    # ------------------------------------------------------------------
    # 스코어링
    # ------------------------------------------------------------------

    def _score_leaf(
        self,
        leaf: Dict,
        fact_bundle: FactBundle,
        ego_is_a: bool,
        is_intersection: bool,
    ) -> float:
        """규칙 테이블 기반으로 leaf 매칭 점수를 계산한다."""
        ego_slot = leaf["A"] if ego_is_a else leaf["B"]
        opp_slot = leaf["B"] if ego_is_a else leaf["A"]
        score = 0.0

        for rule in self.fact_rules:
            fact_name = rule["fact"]
            expected_value = rule["value"]
            slot_type = rule["slot"]  # "ego" or "opponent"
            keywords = rule["keywords"]
            weight = rule["weight"]

            # 교차로 필요 규칙 체크
            if rule.get("requires_intersection") and not is_intersection:
                continue

            # fact 값 확인
            actual_value = fact_bundle.get(fact_name)
            if actual_value is None:
                continue

            # 값 매칭 (bool은 직접 비교, str은 대소문자 무시)
            if not self._value_matches(actual_value, expected_value):
                continue

            # anti_keywords 체크: 이 키워드가 있으면 이 규칙 건너뜀
            anti_kw = rule.get("anti_keywords", [])
            target = ego_slot if slot_type == "ego" else opp_slot
            if anti_kw and any(ak in target for ak in anti_kw):
                continue

            # 키워드 매칭
            if any(kw in target for kw in keywords):
                score += weight

        return score

    @staticmethod
    def _value_matches(actual: Any, expected: Any) -> bool:
        """fact 값이 규칙의 기대값과 일치하는지 검사한다."""
        if isinstance(expected, bool):
            return actual is expected or actual == expected
        if isinstance(expected, str) and isinstance(actual, str):
            return actual.lower() == expected.lower()
        return actual == expected

    # ------------------------------------------------------------------
    # 파생 fact 추론
    # ------------------------------------------------------------------

    def _derive_facts(
        self, fact_bundle: FactBundle, is_intersection: bool
    ) -> Dict[str, Any]:
        """기존 fact로부터 파생 fact를 추론한다."""
        derived: Dict[str, Any] = {}

        # 신호 역추론
        signal = fact_bundle.get("signal_color", "none")
        if is_intersection and signal in self.signal_inference:
            inferred = self.signal_inference[signal]
            if inferred != "unknown":
                derived["opponent_signal"] = inferred

        # 규칙 기반 파생
        for rule in self.derived_facts_config:
            condition = rule["condition"]
            all_match = True
            for cond_key, cond_val in condition.items():
                if cond_key == "is_intersection":
                    if is_intersection != cond_val:
                        all_match = False
                        break
                else:
                    actual = fact_bundle.get(cond_key)
                    if not self._value_matches(actual, cond_val):
                        all_match = False
                        break
            if all_match:
                for dk, dv in rule["derive"].items():
                    derived[dk] = dv

        return derived

    # ------------------------------------------------------------------
    # HITL 관련
    # ------------------------------------------------------------------

    def _find_unresolved(
        self, fact_bundle: FactBundle, is_intersection: bool
    ) -> List[str]:
        """HITL이 필요한 미해결 fact를 찾는다."""
        unresolved = []

        # 교차로인데 신호 감지 실패
        if is_intersection and fact_bundle.get("signal_color") == "none":
            unresolved.append("ego_signal")

        # 대로/소로 구분이 필요한데 정보 없음
        if not fact_bundle.has("road_type"):
            # place가 "대로와소로"(11) 또는 "교차로대로와소로"(28) 관련이면
            unresolved.append("road_priority")

        return unresolved

    # ------------------------------------------------------------------
    # 유틸리티
    # ------------------------------------------------------------------

    def _parse_leaves(self) -> List[Dict]:
        """hierarchy.json에서 차대차 leaf만 파싱한다."""
        leaves = []
        # 차대차만 (scope 제한)
        object_name = "차대차"
        if object_name not in self.hierarchy:
            return leaves

        obj_data = self.hierarchy[object_name]
        for place_name, features in obj_data.items():
            for feature_name, types in features.items():
                for key, leaf in types.items():
                    if isinstance(leaf, dict) and "type" in leaf:
                        leaves.append({
                            "object": object_name,
                            "place": place_name,
                            "feature": feature_name,
                            "type": leaf["type"],
                            "A": leaf["A"],
                            "B": leaf["B"],
                            "negligence_A": leaf["negligence_A"],
                            "negligence_B": leaf["negligence_B"],
                        })
        return leaves

    def _estimate_max_score(self, fact_bundle: FactBundle) -> float:
        """현재 fact에서 가능한 최대 점수를 추정한다."""
        max_score = 0.0
        for rule in self.fact_rules:
            fact_name = rule["fact"]
            expected_value = rule["value"]
            actual = fact_bundle.get(fact_name)
            if actual is not None and self._value_matches(actual, expected_value):
                max_score += rule["weight"]
        return max_score if max_score > 0 else 4.0

    @staticmethod
    def _modal_negligence(candidates: List[Dict]) -> Tuple[int, int]:
        """후보 leaf들의 negligence_A 최빈값을 반환한다."""
        counts: Counter = Counter(int(l["negligence_A"]) for l in candidates)
        if not counts:
            return 50, 50
        modal_a = counts.most_common(1)[0][0]
        return modal_a, 100 - modal_a

    @staticmethod
    def _format_top_k(
        scored: List[Tuple[float, Dict]]
    ) -> List[Tuple[int, int, int, float]]:
        """스코어링 결과를 (type, neg_A, neg_B, score) 튜플 리스트로 변환."""
        return [
            (
                int(leaf["type"]),
                int(leaf["negligence_A"]),
                int(leaf["negligence_B"]),
                round(score, 4),
            )
            for score, leaf in scored
        ]

    @staticmethod
    def _empty_result() -> Dict[str, Any]:
        return {
            "predicted_type": None,
            "negligence_A": 50,
            "negligence_B": 50,
            "confidence": 0.0,
            "top_k": [],
            "unresolved_facts": [],
            "derived_facts": {},
        }
