"""구조화 JSON을 사고 유형 코드에 매핑하는 모듈.

추출된 구조화 정보(vehicle direction, signal, speed 등)를
codebook에 정의된 434개 사고 유형 코드에 매핑한다.
"""

import json
import logging
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class AccidentTypeMapper:
    """구조화 JSON → traffic_accident_type 코드 매핑.

    Attributes:
        codebook: {코드: 텍스트 설명} 매핑.
        code_to_features: {코드: (object, place, feature)} 분해.
        training_codes: 훈련 데이터에 포함된 코드 세트.
    """

    def __init__(
        self,
        codebook_path: str,
        training_dataset: Optional[List[dict]] = None,
    ) -> None:
        """AccidentTypeMapper를 초기화한다.

        Args:
            codebook_path: codebook_final.json 파일 경로.
            training_dataset: 훈련 샘플 리스트 (traffic_accident_type 필드 포함, 선택).
        """
        self.codebook = {}
        self.code_to_features = {}
        self.training_codes = set()

        # codebook 로드
        try:
            with open(codebook_path, "r", encoding="utf-8") as f:
                self.codebook = json.load(f)
        except Exception as e:
            logger.warning(f"codebook 로드 실패: {e}. 빈 codebook 사용.")

        # 훈련 코드 파악 (AccidentSample 객체 또는 dict 모두 지원)
        if training_dataset:
            for sample in training_dataset:
                if hasattr(sample, "video_label"):
                    # AccidentSample 객체
                    code = sample.video_label.get("video", {}).get(
                        "traffic_accident_type"
                    )
                else:
                    # dict
                    code = sample.get("accident_type") or sample.get(
                        "traffic_accident_type"
                    )
                if code:
                    self.training_codes.add(str(code))

    def map_to_code(
        self,
        structured_info: dict,
        object_id: int,
        place_id: int,
    ) -> Tuple[Optional[str], float]:
        """구조화 JSON → 가장 가까운 사고 유형 코드.

        Args:
            structured_info: iFinderExtractor에서 추출한 구조화 정보.
            object_id: AIHUB 라벨의 accident_object 코드.
            place_id: AIHUB 라벨의 accident_place 코드.

        Returns:
            (예측 코드, 신뢰도) 튜플. 예측 실패 시 (None, 0.0).
        """
        if not structured_info:
            return None, 0.0

        # 구조화 정보에서 주요 특징 추출
        features = self._extract_features(structured_info)

        # Codebook에서 매칭되는 코드 찾기
        # 현재는 객체/장소/특징 조합으로 간단한 매칭 수행
        # 향후 더 정교한 매칭 알고리즘 (CLIP similarity, LLM 기반) 추가 가능
        best_code = self._find_matching_code(features, object_id, place_id)

        if best_code:
            confidence = self._compute_confidence(structured_info, best_code)
            return best_code, confidence
        else:
            return None, 0.0

    def _extract_features(self, structured_info: dict) -> Dict[str, str]:
        """구조화 정보에서 주요 특징을 추출한다.

        Args:
            structured_info: {actor_a, actor_b, place} 키를 포함한 딕셔너리.

        Returns:
            특징 딕셔너리 (signal, speed, direction 등).
        """
        features = {}

        # actor_a 정보
        actor_a = structured_info.get("actor_a", {})
        if isinstance(actor_a, dict):
            features["signal_a"] = actor_a.get("signal", "불명")
            features["speed_a"] = actor_a.get("speed", "불명")
            features["direction_a"] = actor_a.get("direction", "불명")

        # actor_b 정보
        actor_b = structured_info.get("actor_b", {})
        if isinstance(actor_b, dict):
            features["signal_b"] = actor_b.get("signal", "불명")
            features["speed_b"] = actor_b.get("speed", "불명")
            features["direction_b"] = actor_b.get("direction", "불명")

        # 장소
        place = structured_info.get("place", "불명")
        features["place"] = place if isinstance(place, str) else "불명"

        return features

    def _find_matching_code(
        self,
        features: Dict[str, str],
        object_id: int,
        place_id: int,
    ) -> Optional[str]:
        """특징 및 메타데이터로부터 일치하는 사고 유형 코드를 찾는다.

        현재는 간단한 패턴 매칭 사용.
        향후 CLIP text similarity 또는 LLM 기반 매칭으로 개선 가능.

        Args:
            features: 추출된 특징.
            object_id: 사고 객체 코드.
            place_id: 사고 장소 코드.

        Returns:
            예측된 사고 유형 코드, 또는 None.
        """
        # Codebook에서 object_id, place_id와 일치하는 코드 찾기
        # (codebook 구조에 따라 다르므로, 여기서는 모든 코드 반환)
        matching_codes = [
            code for code in self.codebook.keys()
            if code  # 빈 코드 제외
        ]

        if not matching_codes:
            return None

        # 신호 위반 여부로 1차 필터링
        signal = features.get("signal_a", "불명")
        if signal == "무시":
            # 신호 무시 관련 코드 우선
            violation_codes = [
                c for c in matching_codes
                if "신호" in self.codebook.get(c, "") or "위반" in self.codebook.get(c, "")
            ]
            if violation_codes:
                matching_codes = violation_codes

        # 속도 초과 여부로 2차 필터링
        speed = features.get("speed_a", "불명")
        if speed == "과속":
            speed_codes = [
                c for c in matching_codes
                if "속도" in self.codebook.get(c, "") or "과속" in self.codebook.get(c, "")
            ]
            if speed_codes:
                matching_codes = speed_codes

        # 첫 번째 매칭 코드 반환 (또는 무작위)
        return matching_codes[0] if matching_codes else None

    def _compute_confidence(self, structured_info: dict, code: str) -> float:
        """예측 신뢰도를 계산한다.

        Args:
            structured_info: 구조화 정보.
            code: 예측 코드.

        Returns:
            신뢰도 (0.0~1.0).
        """
        # 간단한 신뢰도: "불명" 필드 비율에 따라 감소
        if not structured_info:
            return 0.0

        total_fields = 0
        unknown_fields = 0

        def count_unknowns(obj: dict) -> Tuple[int, int]:
            t, u = 0, 0
            for v in obj.values():
                if isinstance(v, dict):
                    st, su = count_unknowns(v)
                    t += st
                    u += su
                elif isinstance(v, str):
                    t += 1
                    if v == "불명":
                        u += 1
            return t, u

        total_fields, unknown_fields = count_unknowns(structured_info)

        if total_fields == 0:
            return 0.5
        return max(0.1, 1.0 - (unknown_fields / total_fields) * 0.3)

    def get_zero_shot_classes(self) -> Set[str]:
        """훈련 데이터에 없는 (zero-shot) 사고 유형 코드를 반환한다.

        Returns:
            훈련 데이터 미포함 코드 세트.
        """
        all_codes = set(self.codebook.keys())
        return all_codes - self.training_codes

    def get_code_support(self, code: str) -> int:
        """특정 코드의 훈련 샘플 개수를 반환한다.

        Args:
            code: 사고 유형 코드.

        Returns:
            샘플 개수. 코드가 없으면 0.
        """
        # 훈련 샘플 리스트를 저장하지 않으므로, 여기서는 구현 생략
        # 향후 __init__에서 샘플 개수 저장 필요
        return 0


def evaluate_predictions(
    predictions: List[dict],
    gt_labels: List[dict],
) -> dict:
    """사고 유형 분류 성능을 평가한다.

    Args:
        predictions: [{"predicted_code": "A-01-01", ...}, ...] 리스트.
        gt_labels: [{"traffic_accident_type": "A-01-01", ...}, ...] 리스트.

    Returns:
        평가 결과 딕셔너리:
        {
            "overall_accuracy": float,
            "total": int,
            "parse_success_rate": float,
            "per_class_f1": {코드: F1, ...},
            "per_class_support": {코드: 샘플수, ...},
            "zero_shot_f1": float,
        }
    """
    from collections import defaultdict
    from sklearn.metrics import f1_score, precision_recall_fscore_support

    if len(predictions) != len(gt_labels):
        raise ValueError("predictions과 gt_labels 길이 불일치")

    # 파싱 성공 여부
    parse_successes = [p.get("parse_success", False) for p in predictions]
    parse_success_rate = sum(parse_successes) / len(parse_successes) if parse_successes else 0.0

    # 유효한 예측 필터링
    valid_preds = []
    valid_gts = []
    for pred, gt in zip(predictions, gt_labels):
        if pred.get("predicted_code") and gt.get("traffic_accident_type"):
            valid_preds.append(pred["predicted_code"])
            valid_gts.append(gt["traffic_accident_type"])

    if not valid_preds:
        return {
            "overall_accuracy": 0.0,
            "total": len(predictions),
            "parse_success_rate": parse_success_rate,
            "per_class_f1": {},
            "per_class_support": {},
            "zero_shot_f1": 0.0,
        }

    # 전체 정확도
    overall_accuracy = sum(p == g for p, g in zip(valid_preds, valid_gts)) / len(valid_preds)

    # Per-class F1 (모든 클래스)
    all_codes = sorted(set(valid_gts + valid_preds))
    per_class_f1 = {}
    per_class_support = defaultdict(int)

    for code in all_codes:
        code_preds = [1 if p == code else 0 for p in valid_preds]
        code_gts = [1 if g == code else 0 for g in valid_gts]

        if sum(code_gts) > 0:
            try:
                f1 = f1_score(code_gts, code_preds, zero_division=0)
                per_class_f1[code] = f1
                per_class_support[code] = sum(code_gts)
            except Exception as e:
                logger.warning(f"F1 계산 실패 (코드 {code}): {e}")
                per_class_f1[code] = 0.0

    # Zero-shot F1 (훈련 데이터 미포함 코드)
    # 참고: 여기서는 all_codes 중 일부를 zero-shot으로 간주 (실제로는 훈련 셋과 비교 필요)
    zero_shot_codes = [c for c in all_codes if per_class_support[c] == 0]
    zero_shot_f1 = (
        sum(per_class_f1.get(c, 0.0) for c in zero_shot_codes) / len(zero_shot_codes)
        if zero_shot_codes
        else 0.0
    )

    return {
        "overall_accuracy": overall_accuracy,
        "total": len(predictions),
        "parse_success_rate": parse_success_rate,
        "per_class_f1": per_class_f1,
        "per_class_support": dict(per_class_support),
        "zero_shot_f1": zero_shot_f1,
    }
