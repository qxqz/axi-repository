"""LLM API 클라이언트 (Claude 또는 OpenAI).

Temperature sampling으로 다양한 description 생성.
"""

import json
import os
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class LLMConfig:
    """LLM 설정."""

    provider: str
    model: str
    api_key: Optional[str] = None
    max_retries: int = 3
    timeout: int = 30


class ClaudeClient:
    """Claude API 클라이언트."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
    ) -> None:
        """Claude 클라이언트 초기화.

        Args:
            api_key: ANTHROPIC_API_KEY 환경변수에서 자동 로드.
            model: 사용할 Claude 모델.

        Raises:
            ValueError: ANTHROPIC_API_KEY가 설정되지 않은 경우.
            ImportError: anthropic 패키지가 설치되지 않은 경우.
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY 환경변수가 설정되어 있지 않습니다")

        self.model = model

        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=self.api_key)
        except ImportError:
            raise ImportError("anthropic 패키지를 설치해주세요: pip install anthropic")

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 100,
        system_message: Optional[str] = None,
    ) -> str:
        """Claude로 텍스트 생성.

        Args:
            prompt: 사용자 프롬프트.
            temperature: 0.0 ~ 2.0 (낮을수록 일관성, 높을수록 다양성).
            max_tokens: 최대 생성 토큰 수.
            system_message: 시스템 메시지 (선택).

        Returns:
            생성된 텍스트.

        Raises:
            RuntimeError: Claude API 호출 실패.
        """
        messages = [{"role": "user", "content": prompt}]

        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages
        }

        if system_message:
            kwargs["system"] = system_message

        try:
            response = self.client.messages.create(**kwargs)
            return response.content[0].text
        except Exception as e:
            raise RuntimeError(f"Claude API 호출 실패: {str(e)}")


class OpenAIClient:
    """OpenAI API 클라이언트 (대체용)"""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        """
        Args:
            api_key: OPENAI_API_KEY 환경변수에서 자동 로드
            model: 사용할 OpenAI 모델
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY 환경변수가 설정되어 있지 않습니다")

        self.model = model

        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError("openai 패키지를 설치해주세요: pip install openai")

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 100,
        system_message: Optional[str] = None
    ) -> str:
        """
        OpenAI로 텍스트 생성

        Args:
            prompt: 사용자 프롬프트
            temperature: 0.0 ~ 2.0
            max_tokens: 최대 생성 토큰 수
            system_message: 시스템 메시지 (선택)

        Returns:
            생성된 텍스트
        """
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"OpenAI API 호출 실패: {str(e)}")


class UniversalLLMClient:
    """Claude 또는 OpenAI를 통합하는 클라이언트"""

    def __init__(self, config: LLMConfig):
        """
        Args:
            config: LLMConfig 객체
        """
        self.config = config

        if config.provider.lower() == "claude":
            self.client = ClaudeClient(api_key=config.api_key, model=config.model)
        elif config.provider.lower() == "openai":
            self.client = OpenAIClient(api_key=config.api_key, model=config.model)
        else:
            raise ValueError(f"지원하지 않는 provider: {config.provider}")

    def generate_batch(
        self,
        prompts: List[dict],
        temperatures: Optional[List[float]] = None,
        system_message: Optional[str] = None
    ) -> List[dict]:
        """
        여러 프롬프트에 대해 다양한 temperature로 생성

        Args:
            prompts: [{"prompt": "...", "accident_type": "...", "temperature": 0.5}, ...]
            temperatures: 덮어쓸 temperature 리스트 (선택)
            system_message: 시스템 메시지

        Returns:
            [{"prompt": "...", "generated_text": "...", "temperature": 0.5}, ...]
        """
        results = []

        for prompt_data in prompts:
            prompt = prompt_data.get("prompt", "")
            temp = temperatures[0] if temperatures else prompt_data.get("temperature", 0.7)

            try:
                generated = self.client.generate(
                    prompt=prompt,
                    temperature=temp,
                    max_tokens=50,
                    system_message=system_message
                )
                results.append({
                    "prompt": prompt,
                    "generated_text": generated.strip(),
                    "temperature": temp,
                    "accident_type": prompt_data.get("accident_type"),
                    "success": True
                })
            except Exception as e:
                results.append({
                    "prompt": prompt,
                    "generated_text": None,
                    "temperature": temp,
                    "accident_type": prompt_data.get("accident_type"),
                    "success": False,
                    "error": str(e)
                })

        return results


# 단순 모킹 클라이언트 (테스트용, API 비용 절감)
class MockLLMClient:
    """테스트용 모킹 클라이언트 (실제 API 호출 없음)"""

    def __init__(self):
        # 사고 유형별 미리 정의된 설명문
        self.reason_templates = {
            "0_1_5": [  # 차대차, 교차로, 신호무시
                "신호를 무시했다",
                "빨간 신호 무시",
                "교차로에서 신호 위반",
                "신호등을 지나친 것"
            ],
            "0_1_0": [  # 차대차, 교차로, 속도과다
                "속도 초과로 인한 회피 불가",
                "과도한 속도",
                "감속을 하지 않았다",
                "속도 조절 실패"
            ]
        }

        self.avoidance_templates = {
            "0_1_5": [
                "신호 준수하기",
                "신호등 확인 후 진행",
                "신호 대기하기",
                "신호 준수 습관화"
            ],
            "0_1_0": [
                "속도 감속하기",
                "안전 속도 유지",
                "감속 후 진행",
                "속도 제한 준수"
            ]
        }

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 100,
        system_message: Optional[str] = None
    ) -> str:
        """모킹 생성 (temperature로 변동 가능하도록 구현)"""
        # 프롬프트에서 accident_type 추출
        if "신호 무시" in prompt or "신호 위반" in prompt:
            key = "0_1_5"
        elif "속도" in prompt:
            key = "0_1_0"
        else:
            key = "0_1_5"

        # temperature가 높을수록 다양한 응답 반환 (인덱스 변경)
        idx = int(temperature * 4) % 4
        is_reason = "이유" in prompt or "설명" in prompt

        if is_reason:
            return self.reason_templates.get(key, ["설명 불가"])[idx]
        else:
            return self.avoidance_templates.get(key, ["조치 불가"])[idx]

    def generate_batch(self, prompts: List[dict], **kwargs) -> List[dict]:
        """배치 생성"""
        results = []
        for prompt_data in prompts:
            text = self.generate(
                prompt=prompt_data.get("prompt", ""),
                temperature=prompt_data.get("temperature", 0.7)
            )
            results.append({
                "prompt": prompt_data.get("prompt"),
                "generated_text": text,
                "temperature": prompt_data.get("temperature"),
                "accident_type": prompt_data.get("accident_type"),
                "success": True
            })
        return results


if __name__ == "__main__":
    # 테스트: Mock 클라이언트
    print("=== Mock LLM Test ===")
    mock_client = MockLLMClient()

    test_prompts = [
        {
            "accident_type": "0_1_5",
            "temperature": 0.3,
            "prompt": "이유를 설명해주세요"
        },
        {
            "accident_type": "0_1_5",
            "temperature": 0.7,
            "prompt": "이유를 설명해주세요"
        }
    ]

    results = mock_client.generate_batch(test_prompts)
    for result in results:
        print(f"Temp {result['temperature']}: {result['generated_text']}")
