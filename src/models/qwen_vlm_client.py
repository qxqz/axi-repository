"""Qwen2.5-VL-7B 기반 멀티모달 VLM 클라이언트.

이미지와 텍스트를 입력받아 구조화된 텍스트(JSON)를 생성하는 VLM.
"""

from typing import List, Optional

import torch
from PIL import Image


class QwenVLMClient:
    """Qwen2.5-VL-7B을 이용한 비전-언어 모델 클라이언트.

    Attributes:
        model: 로드된 Qwen2.5-VL 모델.
        processor: 토크나이저/프로세서.
        device: 모델이 실행되는 디바이스 ("cuda" 또는 "cpu").
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device_map: str = "auto",
    ) -> None:
        """Qwen2.5-VL 모델을 초기화한다.

        Args:
            model_name: HuggingFace 모델 ID.
            device_map: transformers device_map (e.g., "auto", "cuda", "cpu").

        Raises:
            ImportError: transformers 패키지가 설치되지 않은 경우.
            RuntimeError: 모델 로드 실패 시.
        """
        try:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError:
            raise ImportError(
                "transformers 패키지를 설치해주세요: pip install transformers>=4.47.0"
            )

        try:
            print("[VLM] AutoProcessor 로드 중...")
            self.processor = AutoProcessor.from_pretrained(
                model_name,
                trust_remote_code=True,
            )
            print("[VLM] Qwen2_5_VLForConditionalGeneration 모델 로드 중...")
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map=device_map,
                trust_remote_code=True,
            )
            self.device = (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            print(f"[VLM] 모델 로드 완료 (device: {self.device})")
        except Exception as e:
            raise RuntimeError(f"Qwen2.5-VL 모델 로드 실패: {str(e)}")

    def generate_with_images(
        self,
        prompt: str,
        frames_b64: Optional[List[str]] = None,
        frames_pil: Optional[List[Image.Image]] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ) -> str:
        """이미지(들)과 텍스트 프롬프트로부터 텍스트를 생성한다.

        프레임은 base64 문자열 또는 PIL Image 중 하나로 제공되어야 한다.

        Args:
            prompt: 텍스트 프롬프트. 예: "다음 이미지를 설명해주세요."
            frames_b64: base64 인코딩된 JPEG 문자열 리스트 (선택).
            frames_pil: PIL Image 객체 리스트 (선택).
            max_new_tokens: 최대 생성 토큰 수.
            temperature: 샘플링 온도 (낮을수록 결정적).

        Returns:
            생성된 텍스트.

        Raises:
            ValueError: 프레임이 제공되지 않은 경우.
            RuntimeError: 생성 실패 시.
        """
        if frames_b64 is None and frames_pil is None:
            raise ValueError("frames_b64 또는 frames_pil 중 하나는 반드시 제공되어야 합니다")

        # PIL 이미지로 변환
        images = []
        if frames_b64:
            images.extend(self._base64_to_pil_batch(frames_b64))
        if frames_pil:
            images.extend(frames_pil)

        # 프롬프트 구성 (Qwen2.5-VL 포맷)
        formatted_prompt = self._format_prompt(prompt, len(images))

        try:
            inputs = self.processor(
                text=formatted_prompt,
                images=images,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0.0,
                )

            response = self.processor.batch_decode(
                output_ids,
                skip_special_tokens=True,
            )[0]

            return response
        except Exception as e:
            raise RuntimeError(f"Qwen2.5-VL 생성 실패: {str(e)}")

    @staticmethod
    def _format_prompt(prompt: str, num_images: int) -> str:
        """Qwen2.5-VL 형식의 프롬프트를 구성한다.

        Args:
            prompt: 사용자 프롬프트.
            num_images: 이미지 개수.

        Returns:
            포맷된 프롬프트 문자열.
        """
        # Qwen2.5-VL은 <image> 토큰을 통해 이미지를 지정
        image_tokens = "".join(f"<image_{i + 1}>" for i in range(num_images))
        return f"{image_tokens}\n{prompt}"

    @staticmethod
    def _base64_to_pil(b64_str: str) -> Image.Image:
        """base64 문자열을 PIL Image로 변환한다.

        Args:
            b64_str: base64 인코딩된 JPEG 문자열.

        Returns:
            PIL Image 객체.

        Raises:
            ValueError: 디코딩 실패 시.
        """
        import base64
        from io import BytesIO

        try:
            img_bytes = base64.b64decode(b64_str)
            img = Image.open(BytesIO(img_bytes))
            return img
        except Exception as e:
            raise ValueError(f"base64 디코딩 실패: {str(e)}")

    @classmethod
    def _base64_to_pil_batch(cls, b64_list: List[str]) -> List[Image.Image]:
        """base64 문자열 리스트를 PIL Image 리스트로 변환한다.

        디코딩 실패한 항목은 제외한다.

        Args:
            b64_list: base64 문자열 리스트.

        Returns:
            PIL Image 리스트.
        """
        images = []
        for b64_str in b64_list:
            try:
                images.append(cls._base64_to_pil(b64_str))
            except ValueError:
                continue
        return images
