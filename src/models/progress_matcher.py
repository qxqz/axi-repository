"""행동 기반 hierarchy 매칭으로 과실비율을 예측하는 모듈.

라벨의 vehicle_a/b_progress_info 코드(텍스트)를 받아
hierarchy.json의 leaf (A행동, B행동) 쌍과 매칭하여 과실비율을 반환한다.

매칭 전략:
    1. object_id + place_id로 후보 leaf 필터링
    2. 자차 행동 텍스트를 A 슬롯에 매칭 (촬영자=A인 경우)
    3. 자차 행동 텍스트를 B 슬롯에 매칭 (촬영자=B인 경우)
    4. 상대차 행동 텍스트로 추가 필터링 (있는 경우)
    5. 신호 역추론: 자차 신호 → 상대 신호 추론
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# 교차로 장소 place_id 집합 (신호 역추론 적용 대상)
_INTERSECTION_PLACE_IDS = {1, 2, 3, 6}  # 사거리신호없음, 사거리신호있음, T자형, 회전교차로

# 자차 신호 → 상대 신호 역추론 규칙 (교차로 한정)
# 자차 녹색 직진 시 교차 방향은 적색
_SIGNAL_INFERENCE: Dict[str, str] = {
    "green": "red",
    "red": "unknown",    # 상대도 적색일 수 있고 아닐 수도
    "yellow": "unknown",
    "none": "unknown",
}


class ProgressMatcher:
    """자차/상대차 행동 텍스트 → hierarchy leaf 매칭 → 과실비율 예측.

    Attributes:
        hierarchy: hierarchy.json 로드 결과.
        mapping: mapping.json 로드 결과.
        leaves: 전체 leaf 리스트 (사전 파싱).
    """

    def __init__(self, hierarchy_path: str, mapping_path: str) -> None:
        """ProgressMatcher를 초기화한다.

        Args:
            hierarchy_path: hierarchy.json 파일 경로.
            mapping_path: mapping.json 파일 경로.
        """
        with open(hierarchy_path, "r", encoding="utf-8") as f:
            self.hierarchy: Dict = json.load(f)
        with open(mapping_path, "r", encoding="utf-8") as f:
            self.mapping: Dict = json.load(f)

        # 행동 코드 → 텍스트 매핑
        self.a_progress_map: Dict[int, str] = {
            int(k): v for k, v in self.mapping.get("a_progress", {}).items()
        }
        self.b_progress_map: Dict[int, str] = {
            int(k): v for k, v in self.mapping.get("b_progress", {}).items()
        }
        self.object_map: Dict[int, str] = {
            int(k): v for k, v in self.mapping.get("object", {}).items()
        }
        self.place_map: Dict[int, str] = {
            int(k): v for k, v in self.mapping.get("place", {}).items()
        }

        # 전체 leaf 사전 파싱
        self.leaves: List[Dict] = self._parse_leaves()
        logger.info(f"ProgressMatcher 초기화 완료: leaf {len(self.leaves)}개")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_progress_text(self, code: int, is_a_slot: bool) -> Optional[str]:
        """행동 코드를 텍스트로 변환한다.

        Args:
            code: vehicle_a/b_progress_info 정수 코드.
            is_a_slot: True이면 a_progress 맵 사용, False이면 b_progress 맵.

        Returns:
            행동 텍스트. 코드가 없으면 None.
        """
        mapping = self.a_progress_map if is_a_slot else self.b_progress_map
        return mapping.get(code)

    def match(
        self,
        object_id: int,
        place_id: int,
        ego_progress_code: int,
        ego_is_a: bool,
        opponent_progress_code: Optional[int] = None,
        ego_signal: Optional[str] = None,
    ) -> Tuple[Optional[int], int, int, float]:
        """자차 행동 코드 기반으로 hierarchy leaf를 매칭하여 과실비율을 반환한다.

        촬영자=A인 경우(ego_is_a=True):
            - 자차 행동 → a_progress 텍스트 → leaf.A와 매칭
            - 상대 행동 → b_progress 텍스트 → leaf.B와 매칭
        촬영자=B인 경우(ego_is_a=False):
            - 자차 행동 → b_progress 텍스트 → leaf.B와 매칭
            - 상대 행동 → a_progress 텍스트 → leaf.A와 매칭

        Args:
            object_id: 사고 객체 코드 (0~3).
            place_id: 사고 장소 코드 (0~14).
            ego_progress_code: 자차 행동 정수 코드.
            ego_is_a: True이면 촬영자=A, False이면 촬영자=B.
            opponent_progress_code: 상대차 행동 코드 (없으면 None).
            ego_signal: 자차 신호 상태 ("red"|"green"|"yellow"|"none"|None).

        Returns:
            (predicted_type, negligence_A, negligence_B, confidence) 튜플.
            매칭 실패 시 (None, 50, 50, 0.0).
        """
        object_name = self.object_map.get(object_id)
        place_name = self.place_map.get(place_id)
        if not object_name or not place_name:
            return None, 50, 50, 0.0

        # 자차/상대차 행동 텍스트 변환
        if ego_is_a:
            ego_text = self.a_progress_map.get(ego_progress_code)
            opp_text = (
                self.b_progress_map.get(opponent_progress_code)
                if opponent_progress_code is not None
                else None
            )
        else:
            ego_text = self.b_progress_map.get(ego_progress_code)
            opp_text = (
                self.a_progress_map.get(opponent_progress_code)
                if opponent_progress_code is not None
                else None
            )

        if ego_text is None:
            logger.debug(f"행동 코드 미매핑: code={ego_progress_code}, is_a={ego_is_a}")
            return None, 50, 50, 0.0

        # 신호 역추론
        inferred_opp_signal: Optional[str] = None
        if ego_signal and place_id in _INTERSECTION_PLACE_IDS:
            inferred_opp_signal = _SIGNAL_INFERENCE.get(ego_signal)
            if inferred_opp_signal == "unknown":
                inferred_opp_signal = None

        # 후보 leaf 필터링 (object + place)
        candidates = [
            l for l in self.leaves
            if l["object"] == object_name and l["place"] == place_name
        ]
        if not candidates:
            return None, 50, 50, 0.0

        # 각 leaf 스코어링
        scored = []
        for leaf in candidates:
            score = self._score_leaf(
                leaf=leaf,
                ego_text=ego_text,
                opp_text=opp_text,
                ego_is_a=ego_is_a,
                ego_signal=ego_signal,
                inferred_opp_signal=inferred_opp_signal,
            )
            scored.append((score, leaf))

        if not scored:
            return None, 50, 50, 0.0

        best_score, best_leaf = max(scored, key=lambda x: x[0])

        if best_score <= 0.0:
            # 매칭 실패 → modal fallback
            neg_a, neg_b = self._modal_negligence(candidates)
            return None, neg_a, neg_b, 0.0

        predicted_type = int(best_leaf["type"])
        neg_a = int(best_leaf["negligence_A"])
        neg_b = int(best_leaf["negligence_B"])
        # confidence: 정규화된 점수 (최대 3.0 기준)
        confidence = round(min(1.0, best_score / 3.0), 4)

        return predicted_type, neg_a, neg_b, confidence

    # ------------------------------------------------------------------
    # 내부 메서드
    # ------------------------------------------------------------------

    def _parse_leaves(self) -> List[Dict]:
        """hierarchy.json에서 모든 leaf를 파싱하여 리스트로 반환한다."""
        leaves = []

        def _collect(node: Dict, path: List[str]) -> None:
            if "type" in node and "A" in node and "B" in node:
                leaves.append({
                    "object": path[0] if len(path) > 0 else "",
                    "place": path[1] if len(path) > 1 else "",
                    "feature": path[2] if len(path) > 2 else "",
                    "type": node["type"],
                    "A": node["A"],
                    "B": node["B"],
                    "negligence_A": node["negligence_A"],
                    "negligence_B": node["negligence_B"],
                })
            else:
                for k, v in node.items():
                    if isinstance(v, dict):
                        _collect(v, path + [k])

        _collect(self.hierarchy, [])
        return leaves

    def _score_leaf(
        self,
        leaf: Dict,
        ego_text: str,
        opp_text: Optional[str],
        ego_is_a: bool,
        ego_signal: Optional[str],
        inferred_opp_signal: Optional[str],
    ) -> float:
        """leaf와 자차/상대차 행동 텍스트의 매칭 점수를 계산한다.

        점수 구성:
            - 자차 행동 완전 일치: 2.0점
            - 상대차 행동 완전 일치: 1.0점
            - 자차 신호 키워드 포함: 0.5점
            - 추론된 상대 신호 키워드 포함: 0.3점

        Args:
            leaf: hierarchy leaf dict.
            ego_text: 자차 행동 텍스트.
            opp_text: 상대차 행동 텍스트 (없으면 None).
            ego_is_a: True이면 자차=A슬롯, False이면 자차=B슬롯.
            ego_signal: 자차 신호 상태.
            inferred_opp_signal: 추론된 상대차 신호 상태.

        Returns:
            매칭 점수 (0.0 이상).
        """
        ego_slot = leaf["A"] if ego_is_a else leaf["B"]
        opp_slot = leaf["B"] if ego_is_a else leaf["A"]
        score = 0.0

        # 자차 행동 완전 일치
        if ego_text == ego_slot:
            score += 2.0
        # 자차 행동 부분 포함
        elif ego_text in ego_slot or ego_slot in ego_text:
            score += 0.8

        # 상대차 행동 완전 일치
        if opp_text is not None:
            if opp_text == opp_slot:
                score += 1.0
            elif opp_text in opp_slot or opp_slot in opp_text:
                score += 0.4

        # 자차 신호 키워드 매칭
        if ego_signal and ego_signal != "none":
            signal_kw = {
                "green": ["녹색신호", "녹색"],
                "red": ["적색신호"],
                "yellow": ["황색신호"],
            }.get(ego_signal, [])
            if any(kw in ego_slot for kw in signal_kw):
                score += 0.5

        # 추론된 상대 신호 키워드 매칭
        if inferred_opp_signal:
            opp_signal_kw = {
                "red": ["적색신호"],
                "green": ["녹색신호", "녹색"],
                "yellow": ["황색신호"],
            }.get(inferred_opp_signal, [])
            if any(kw in opp_slot for kw in opp_signal_kw):
                score += 0.3

        return score

    def match_by_cv(
        self,
        object_id: int,
        place_id: int,
        ego_is_a: bool,
        cv_features: Dict,
    ) -> Tuple[Optional[int], int, int, float]:
        """CV feature만으로 hierarchy leaf를 매칭하여 과실비율을 반환한다.

        라벨 행동 코드 없이 영상에서 추출한 CV feature
        (is_rear_end, signal_color, ego_motion_type, is_centerline_cross)만으로
        object+place 후보 leaf들을 스코어링한다.

        ego_is_a=True (촬영자=A):
            - ego_slot = leaf["A"], opp_slot = leaf["B"]
        ego_is_a=False (촬영자=B):
            - ego_slot = leaf["B"], opp_slot = leaf["A"]

        Args:
            object_id: 사고 객체 코드 (0~3).
            place_id: 사고 장소 코드 (0~14).
            ego_is_a: True=촬영자A, False=촬영자B.
            cv_features: FeatureScorer.extract_features() 반환 dict.
                {
                    "is_rear_end": bool,
                    "signal_color": "red"|"green"|"yellow"|"none",
                    "is_centerline_cross": bool,
                    "ego_motion_type": "straight"|"lane_change"|"turning"|"unknown",
                }

        Returns:
            (predicted_type, negligence_A, negligence_B, confidence) 튜플.
            매칭 실패 시 (None, modal_A, modal_B, 0.0).
        """
        object_name = self.object_map.get(object_id)
        place_name = self.place_map.get(place_id)
        if not object_name or not place_name:
            return None, 50, 50, 0.0

        candidates = [
            l for l in self.leaves
            if l["object"] == object_name and l["place"] == place_name
        ]
        if not candidates:
            return None, 50, 50, 0.0

        is_intersection = place_id in _INTERSECTION_PLACE_IDS

        scored = []
        for leaf in candidates:
            score = self._score_leaf_by_cv(
                leaf=leaf,
                ego_is_a=ego_is_a,
                cv_features=cv_features,
                is_intersection=is_intersection,
            )
            scored.append((score, leaf))

        best_score, best_leaf = max(scored, key=lambda x: x[0])

        if best_score <= 0.0:
            neg_a, neg_b = self._modal_negligence(candidates)
            return None, neg_a, neg_b, 0.0

        predicted_type = int(best_leaf["type"])
        neg_a = int(best_leaf["negligence_A"])
        neg_b = int(best_leaf["negligence_B"])
        # 최대 가능 점수 4.0 기준 정규화
        confidence = round(min(1.0, best_score / 4.0), 4)

        return predicted_type, neg_a, neg_b, confidence

    def _score_leaf_by_cv(
        self,
        leaf: Dict,
        ego_is_a: bool,
        cv_features: Dict,
        is_intersection: bool,
    ) -> float:
        """CV feature 기반으로 leaf 매칭 점수를 계산한다.

        Args:
            leaf: hierarchy leaf dict.
            ego_is_a: True=자차가 A슬롯, False=자차가 B슬롯.
            cv_features: extract_features() 반환 dict.
            is_intersection: 교차로 여부 (신호 역추론 적용).

        Returns:
            매칭 점수 (0.0 이상).
        """
        ego_slot = leaf["A"] if ego_is_a else leaf["B"]
        opp_slot = leaf["B"] if ego_is_a else leaf["A"]
        score = 0.0

        is_rear_end = cv_features.get("is_rear_end", False)
        signal = cv_features.get("signal_color", "none")
        motion = cv_features.get("ego_motion_type", "unknown")
        centerline = cv_features.get("is_centerline_cross", False)

        # 추돌: 자차가 후행 추돌한 경우
        if is_rear_end:
            if any(kw in ego_slot for kw in ["후행추돌", "추돌"]):
                score += 2.0
            if any(kw in opp_slot for kw in ["선행직진", "주정차", "선행"]):
                score += 1.0

        # 자차 신호
        if signal == "red":
            if "적색신호" in ego_slot:
                score += 2.0
        elif signal == "green":
            if any(kw in ego_slot for kw in ["녹색신호", "녹색"]):
                score += 2.0
            # 교차로에서 자차 녹색 → 상대 적색 역추론
            if is_intersection and "적색신호" in opp_slot:
                score += 1.5
        elif signal == "yellow":
            if "황색신호" in ego_slot:
                score += 1.5

        # 자차 움직임
        if motion == "straight":
            if any(kw in ego_slot for kw in ["직진", "직진선진입", "직진후진입", "직진동시진입"]):
                score += 1.0
        elif motion == "lane_change":
            if any(kw in ego_slot for kw in ["진로변경", "차로변경"]):
                score += 1.5
        elif motion == "turning":
            if any(kw in ego_slot for kw in ["좌회전", "우회전", "유턴"]):
                score += 1.0

        # 상대차 중앙선 침범
        if centerline:
            if any(kw in opp_slot for kw in ["중앙선침범", "역주행", "중앙선을침범"]):
                score += 2.0

        return score

    @staticmethod
    def _modal_negligence(candidates: List[Dict]) -> Tuple[int, int]:
        """후보 leaf들의 negligence_A 최빈값을 반환한다.

        Args:
            candidates: object+place 기준 필터링된 leaf 리스트.

        Returns:
            (modal_negligence_A, modal_negligence_B) 튜플.
        """
        from collections import Counter
        counts: Counter = Counter(int(l["negligence_A"]) for l in candidates)
        if not counts:
            return 50, 50
        modal_a = counts.most_common(1)[0][0]
        return modal_a, 100 - modal_a
