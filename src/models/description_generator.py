"""
Temperature Sampling을 이용한 사고 설명문 생성기.

AIHUB 사고 유형별로 다양한 설명문을 생성하여
분류 LLM의 오버피팅을 방지하는 데이터 증강 모듈.
"""

import json
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class DescriptionSample:
    """생성된 설명문 샘플."""

    accident_type: int
    accident_type_text: str
    description_type: str
    temperature: float
    text: str


class AccidentDescriptionGenerator:
    """사고 유형별 설명문 생성기.

    사용 방법:
        1. mapping.json과 hierarchy.json 로드
        2. generate_for_type()으로 각 사고 유형별 다양한 설명문 생성
        3. 생성된 설명문으로 분류 LLM 파인튜닝
    """

    def __init__(self, mapping_path: str, hierarchy_path: str) -> None:
        """사고 유형 생성기 초기화.

        Args:
            mapping_path: mapping.json (object, place, feature 코드 → 텍스트).
            hierarchy_path: hierarchy.json (object+place+feature 유효성 검사).
        """
        with open(mapping_path, 'r', encoding='utf-8') as f:
            self.mapping = json.load(f)

        with open(hierarchy_path, 'r', encoding='utf-8') as f:
            self.hierarchy = json.load(f)

        # 사고 특징(feature) 매핑
        self.feature_map = {
            int(k): v for k, v in self.mapping.get("feature", {}).items()
        }
        # 장소(place) 매핑
        self.place_map = {
            int(k): v for k, v in self.mapping.get("place", {}).items()
        }
        # 객체(object) 매핑
        self.object_map = {
            int(k): v for k, v in self.mapping.get("object", {}).items()
        }

    def _get_accident_type_description(
        self, object_id: int, place_id: int, feature_id: int
    ) -> str:
        """object, place, feature 조합으로부터 사고 설명 생성.

        예:
            object=0(차대차), place=1(사거리-신호등), feature=5(신호무시)
            → "교차로에서 신호를 무시한 차대차 사고"

        Args:
            object_id: 사고 객체 코드.
            place_id: 사고 장소 코드.
            feature_id: 사고 특징 코드.

        Returns:
            생성된 사고 설명 문자열.
        """
        parts = []

        # 장소
        if place_id in self.place_map:
            parts.append(self.place_map[place_id])

        # 특징 (원인)
        if feature_id != -1 and feature_id in self.feature_map:
            parts.append(self.feature_map[feature_id])

        # 객체
        if object_id in self.object_map:
            parts.append(self.object_map[object_id])

        return " ".join(parts) if parts else f"유형 {object_id}-{place_id}-{feature_id}"

    def generate_reason_prompts(
        self,
        object_id: int,
        place_id: int,
        feature_id: int,
        temperatures: Optional[List[float]] = None
    ) -> List[str]:
        """
        사고 원인(reason) 설명문 생성용 프롬프트

        Args:
            object_id, place_id, feature_id: 사고 특성
            temperatures: [0.1, 0.3, 0.5, 0.7, 0.9] 등

        Returns:
            LLM에 전달할 프롬프트 리스트
        """
        if temperatures is None:
            temperatures = [0.3, 0.5, 0.7, 0.9]

        accident_desc = self._get_accident_type_description(object_id, place_id, feature_id)

        prompts = []
        for temp in temperatures:
            prompt = f"""사고 유형: {accident_desc}

위 사고가 발생한 이유를 간단하고 명확하게 설명해주세요. (한국어, 3-10단어)

예시:
- "신호 무시했다"
- "속도 초과로 인한 회피 불가"
- "안전거리 미확보"
- "차선 변경 중 충돌"

설명 (한글, 3-10단어):"""

            prompts.append({
                "accident_type": f"{object_id}_{place_id}_{feature_id}",
                "accident_desc": accident_desc,
                "temperature": temp,
                "prompt": prompt
            })

        return prompts

    def generate_avoidance_prompts(
        self,
        object_id: int,
        place_id: int,
        feature_id: int,
        temperatures: Optional[List[float]] = None
    ) -> List[str]:
        """
        사고 회피(avoidance) 설명문 생성용 프롬프트

        Args:
            object_id, place_id, feature_id: 사고 특성
            temperatures: [0.1, 0.3, 0.5, 0.7, 0.9] 등

        Returns:
            LLM에 전달할 프롬프트 리스트
        """
        if temperatures is None:
            temperatures = [0.3, 0.5, 0.7, 0.9]

        accident_desc = self._get_accident_type_description(object_id, place_id, feature_id)

        prompts = []
        for temp in temperatures:
            prompt = f"""사고 유형: {accident_desc}

위 사고를 피하기 위해 필요한 조치를 간단하고 명확하게 설명해주세요. (한국어, 3-10단어)

예시:
- "신호 준수하기"
- "속도 감속 및 전방 주시"
- "안전거리 확보"
- "차선 변경 전 확인"

예방 조치 (한글, 3-10단어):"""

            prompts.append({
                "accident_type": f"{object_id}_{place_id}_{feature_id}",
                "accident_desc": accident_desc,
                "temperature": temp,
                "prompt": prompt
            })

        return prompts

    def get_valid_combinations(self) -> List[tuple]:
        """
        hierarchy.json에서 유효한 (object, place, feature) 조합만 추출

        Returns:
            [(object_id, place_id, feature_id), ...] 리스트
        """
        combinations = []

        # hierarchy.json 구조: {object_place: [feature_list]}
        # object_place 포맷: "0_1" (object_id_place_id)
        for object_place_str, features in self.hierarchy.items():
            try:
                object_id, place_id = map(int, object_place_str.split("_"))
            except (ValueError, IndexError):
                continue

            for feature_id in features:
                if isinstance(feature_id, int) and feature_id >= 0:
                    combinations.append((object_id, place_id, feature_id))

        return combinations


class DescriptionDatasetBuilder:
    """
    Temperature sampling으로 생성된 설명문 데이터셋 구축

    프로세스:
    1. AIHUB 샘플별 (object, place, feature) 추출
    2. AccidentDescriptionGenerator로 프롬프트 생성
    3. LLM API 호출 (temperature 변화 주며 반복)
    4. 생성된 설명문 저장
    """

    def __init__(self, generator: AccidentDescriptionGenerator):
        self.generator = generator
        self.descriptions = []

    def add_sample(
        self,
        sample_id: str,
        object_id: int,
        place_id: int,
        feature_id: int,
        negligence_rate_a: int,
        negligence_rate_b: int
    ):
        """
        AIHUB 샘플 메타데이터 추가 및 프롬프트 생성

        Args:
            sample_id: 영상 파일명 (bb_1_...)
            object_id, place_id, feature_id: AIHUB 라벨
            negligence_rate_a, negligence_rate_b: 과실비율
        """
        reason_prompts = self.generator.generate_reason_prompts(
            object_id, place_id, feature_id,
            temperatures=[0.3, 0.5, 0.7, 0.9]
        )
        avoidance_prompts = self.generator.generate_avoidance_prompts(
            object_id, place_id, feature_id,
            temperatures=[0.3, 0.5, 0.7, 0.9]
        )

        self.descriptions.append({
            "sample_id": sample_id,
            "object_id": object_id,
            "place_id": place_id,
            "feature_id": feature_id,
            "negligence_rate_a": negligence_rate_a,
            "negligence_rate_b": negligence_rate_b,
            "reason_prompts": reason_prompts,
            "avoidance_prompts": avoidance_prompts
        })

    def save_prompts(self, output_path: str):
        """생성된 프롬프트를 JSON으로 저장"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.descriptions, f, ensure_ascii=False, indent=2)

    def get_summary(self) -> Dict:
        """데이터셋 통계"""
        return {
            "total_samples": len(self.descriptions),
            "reason_prompts_per_sample": 4,
            "avoidance_prompts_per_sample": 4,
            "total_prompts": len(self.descriptions) * 8,
            "temperatures_per_prompt": [0.3, 0.5, 0.7, 0.9]
        }


if __name__ == "__main__":
    # 테스트 코드
    mapping_path = "/data/cyclamen/repos/car-accident-analysis/config/mapping.json"
    hierarchy_path = "/data/cyclamen/repos/car-accident-analysis/config/hierarchy.json"

    generator = AccidentDescriptionGenerator(mapping_path, hierarchy_path)

    # 샘플 프롬프트 생성
    print("=== Reason Prompts (차대차, 교차로, 신호무시) ===")
    reason_prompts = generator.generate_reason_prompts(
        object_id=0, place_id=1, feature_id=5
    )
    for prompt in reason_prompts:
        print(f"Temp {prompt['temperature']}: {prompt['accident_desc']}")
        print()

    print("=== Avoidance Prompts ===")
    avoidance_prompts = generator.generate_avoidance_prompts(
        object_id=0, place_id=1, feature_id=5
    )
    for prompt in avoidance_prompts:
        print(f"Temp {prompt['temperature']}: {prompt['prompt'][:80]}...")
        print()

    print("=== Valid Combinations ===")
    combos = generator.get_valid_combinations()
    print(f"Total valid combinations: {len(combos)}")
    print(f"Examples: {combos[:5]}")
