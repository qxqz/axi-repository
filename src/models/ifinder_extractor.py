"""iFinder 스타일의 구조화 JSON 추출 모듈.

영상 프레임에서 사고의 구조화된 정보(vehicle direction, signal status, speed 등)를
VLM을 통해 zero-shot으로 추출한다.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional

import numpy as np

from .qwen_vlm_client import QwenVLMClient

logger = logging.getLogger(__name__)


class iFinderExtractor:
    """영상 프레임에서 구조화된 사고 정보를 추출한다.

    Attributes:
        vlm_client: Qwen2.5-VL-7B 클라이언트.
        mapping: {object, place, feature} ID → 한글 텍스트 매핑.
        max_retries: JSON 파싱 실패 시 재시도 횟수.
    """

    # 사고 객체별 스키마 정의
    SCHEMAS = {
        0: {  # 차대차
            "actor_a": {
                "type": "vehicle",
                "direction": ["직진", "좌회전", "우회전", "후진", "정차"],
                "signal": ["준수", "무시", "불명"],
                "speed": ["저속", "정상", "과속"],
                "lane": ["1차선", "2차선", "3차선", "4차선", "중앙선", "불명"],
            },
            "actor_b": {
                "type": "vehicle",
                "direction": ["직진", "좌회전", "우회전", "후진", "정차"],
                "signal": ["준수", "무시", "불명"],
                "speed": ["저속", "정상", "과속"],
                "lane": ["1차선", "2차선", "3차선", "4차선", "중앙선", "불명"],
            },
            "place": ["교차로", "편도2차선", "편도3차선이상", "골목길", "주택가", "기타"],
        },
        1: {  # 차대보행자
            "actor_a": {
                "type": "vehicle",
                "direction": ["직진", "좌회전", "우회전", "후진"],
                "signal": ["준수", "무시", "불명"],
                "speed": ["저속", "정상", "과속"],
            },
            "actor_b": {
                "type": "pedestrian",
                "direction": ["횡단중", "횡단예정", "정차", "불명"],
                "signal": ["준수", "무시", "불명"],
            },
            "place": ["교차로", "횡단보도", "골목길", "주택가", "기타"],
        },
        2: {  # 차량단독
            "actor_a": {
                "type": "vehicle",
                "direction": ["직진", "좌회전", "우회전", "후진"],
                "speed": ["저속", "정상", "과속"],
                "obstacle": ["없음", "고정물", "움직이는물체", "불명"],
            },
            "place": ["교차로", "편도2차선", "편도3차선이상", "골목길", "주택가", "기타"],
        },
    }

    def __init__(
        self,
        vlm_client: QwenVLMClient,
        mapping_path: str,
        max_retries: int = 3,
    ) -> None:
        """iFinderExtractor를 초기화한다.

        Args:
            vlm_client: 초기화된 QwenVLMClient 인스턴스.
            mapping_path: mapping.json 파일 경로.
            max_retries: JSON 파싱 실패 시 재시도 횟수.
        """
        self.vlm_client = vlm_client
        self.max_retries = max_retries

        # mapping.json 로드
        try:
            with open(mapping_path, "r", encoding="utf-8") as f:
                self.mapping = json.load(f)
        except Exception as e:
            logger.warning(f"mapping.json 로드 실패: {e}. 기본값 사용.")
            self.mapping = {"object": {}, "place": {}, "feature": {}}

    def extract(
        self,
        frames_b64: List[str],
        sample_metadata: dict,
    ) -> dict:
        """프레임 리스트에서 구조화된 사고 정보를 추출한다.

        Args:
            frames_b64: base64 인코딩된 프레임 문자열 리스트.
            sample_metadata: 샘플 메타데이터 (accident_object, accident_place 포함).

        Returns:
            추출된 구조화 정보를 포함한 딕셔너리:
            {
                "structured_info": {...} | None (추출 성공 시),
                "parse_success": bool,
                "error": str | None (실패 시)
            }
        """
        object_id = sample_metadata.get("accident_object", 0)
        place_text = self._get_place_text(sample_metadata.get("accident_place", -1))

        # object_id별 스키마 선택
        schema = self.SCHEMAS.get(object_id, self.SCHEMAS[0])

        last_response: str = ""
        for attempt in range(self.max_retries):
            try:
                prompt = self._build_prompt(schema, place_text, object_id)
                response = self.vlm_client.generate_with_images(
                    prompt=prompt,
                    frames_b64=frames_b64,
                    max_new_tokens=512,
                    temperature=0.3,  # 구조화 정보 추출은 낮은 온도 사용
                )
                last_response = response

                structured_info = self._parse_json_response(response)
                if structured_info:
                    return {
                        "structured_info": structured_info,
                        "parse_success": True,
                        "error": None,
                    }
            except Exception as e:
                if attempt == self.max_retries - 1:
                    logger.debug(f"추출 실패 (시도 {attempt + 1}/{self.max_retries}): {e}")
                else:
                    logger.debug(f"재시도 {attempt + 1}/{self.max_retries}: {e}")

        return {
            "structured_info": None,
            "parse_success": False,
            "error": f"JSON 파싱 실패. 마지막 응답(앞300자): {last_response[:300]}",
        }

    def _get_place_text(self, place_id: int) -> str:
        """place_id를 한글 텍스트로 변환한다.

        Args:
            place_id: 장소 코드.

        Returns:
            장소 텍스트 (찾을 수 없으면 "불명").
        """
        if place_id == -1:
            return "불명"
        place_map = self.mapping.get("place", {})
        return place_map.get(str(place_id), f"장소_{place_id}")

    def _build_prompt(self, schema: dict, place_hint: str, object_id: int) -> str:
        """VLM 프롬프트를 구성한다.

        Args:
            schema: 사고 유형별 필드 스키마.
            place_hint: 장소 힌트 (예: "교차로").
            object_id: 사고 객체 코드 (0: 차대차, 1: 차대보행자 등).

        Returns:
            VLM에 전달할 프롬프트 문자열.
        """
        if object_id == 0:  # 차대차
            schema_str = self._schema_to_str(schema)
            return f"""다음 교통사고 영상을 분석하여 아래 JSON 형식으로 구조화된 정보를 추출해주세요.

사고 유형: 차대차
추정 장소: {place_hint}

요구되는 JSON 스키마:
{schema_str}

지시사항:
1. vehicle_a: 사고에 주도적인 역할을 한 차량 (영상 기준 앞쪽)
2. vehicle_b: 상대 차량
3. 각 필드의 값은 반드시 주어진 옵션 중에서만 선택
4. 불명확하면 "불명" 사용
5. 응답은 반드시 ```json ... ``` 형식의 유효한 JSON만 포함

JSON 응답:"""
        elif object_id == 1:  # 차대보행자
            schema_str = self._schema_to_str(schema)
            return f"""다음 교통사고 영상을 분석하여 아래 JSON 형식으로 구조화된 정보를 추출해주세요.

사고 유형: 차대보행자
추정 장소: {place_hint}

요구되는 JSON 스키마:
{schema_str}

지시사항:
1. actor_a: 관련 차량
2. actor_b: 보행자 (이미지에서 보행자의 움직임을 정확히 파악하기 어려울 수 있습니다)
3. 각 필드의 값은 반드시 주어진 옵션 중에서만 선택
4. 불명확하면 "불명" 사용
5. 응답은 반드시 ```json ... ``` 형식의 유효한 JSON만 포함

JSON 응답:"""
        else:  # 차량단독
            schema_str = self._schema_to_str(schema)
            return f"""다음 교통사고 영상을 분석하여 아래 JSON 형식으로 구조화된 정보를 추출해주세요.

사고 유형: 차량단독
추정 장소: {place_hint}

요구되는 JSON 스키마:
{schema_str}

지시사항:
1. actor_a: 관련 차량
2. 각 필드의 값은 반드시 주어진 옵션 중에서만 선택
3. 불명확하면 "불명" 사용
4. 응답은 반드시 ```json ... ``` 형식의 유효한 JSON만 포함

JSON 응답:"""

    @staticmethod
    def _schema_to_str(schema: dict) -> str:
        """스키마 딕셔너리를 텍스트로 변환한다.

        Args:
            schema: 필드 스키마.

        Returns:
            텍스트 표현.
        """
        lines = []
        for key, options in schema.items():
            if isinstance(options, dict):
                lines.append(f'"{key}": {{')
                for subkey, suboptions in options.items():
                    if isinstance(suboptions, list):
                        opts = " | ".join(suboptions)
                        lines.append(f'  "{subkey}": "{opts}",')
                    else:
                        lines.append(f'  "{subkey}": "{suboptions}",')
                lines.append("}")
            elif isinstance(options, list):
                opts = " | ".join(options)
                lines.append(f'"{key}": "{opts}",')
        return "\n".join(lines)

    @staticmethod
    def _parse_json_response(response: str) -> Optional[dict]:
        """LLM 응답에서 JSON을 추출하여 파싱한다.

        ```json ... ``` 블록을 찾아 JSON을 추출한다.

        Args:
            response: LLM 응답 텍스트.

        Returns:
            파싱된 딕셔너리, 또는 실패 시 None.
        """
        # ```json ... ``` 블록 찾기
        json_pattern = r"```json\s*([\s\S]*?)\s*```"
        match = re.search(json_pattern, response)

        json_str = None
        if match:
            json_str = match.group(1)
        else:
            # 블록 없으면 응답 전체를 JSON으로 시도
            json_str = response.strip()

        if not json_str:
            return None

        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.debug(f"JSON 파싱 실패: {e}. 응답: {json_str[:200]}")
            return None
