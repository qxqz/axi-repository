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
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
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

        Qwen2.5-VL 공식 API(apply_chat_template + process_vision_info)를 사용한다.

        Args:
            prompt: 텍스트 프롬프트.
            frames_b64: base64 인코딩된 JPEG 문자열 리스트 (선택).
            frames_pil: PIL Image 객체 리스트 (선택).
            max_new_tokens: 최대 생성 토큰 수.
            temperature: 샘플링 온도 (낮을수록 결정적).

        Returns:
            생성된 텍스트 (입력 프롬프트 제외한 새 토큰만).

        Raises:
            ValueError: 프레임이 제공되지 않은 경우.
            RuntimeError: 생성 실패 시.
        """
        from qwen_vl_utils import process_vision_info

        if frames_b64 is None and frames_pil is None:
            raise ValueError("frames_b64 또는 frames_pil 중 하나는 반드시 제공되어야 합니다")

        # PIL 이미지로 변환
        images: List[Image.Image] = []
        if frames_b64:
            images.extend(self._base64_to_pil_batch(frames_b64))
        if frames_pil:
            images.extend(frames_pil)

        # Qwen2.5-VL 공식 메시지 포맷 구성
        content = []
        for img in images:
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": content}]

        try:
            # apply_chat_template으로 텍스트 구성
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            # process_vision_info로 이미지 처리
            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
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

            # 입력 토큰을 제외하고 새로 생성된 토큰만 디코딩
            input_len = inputs["input_ids"].shape[1]
            new_token_ids = output_ids[:, input_len:]
            response = self.processor.batch_decode(
                new_token_ids,
                skip_special_tokens=True,
            )[0]

            return response
        except Exception as e:
            raise RuntimeError(f"Qwen2.5-VL 생성 실패: {str(e)}")

    @staticmethod
    def _base64_to_pil(b64_str: str) -> Image.Image:
        """base64 문자열을 PIL Image로 변환한다."""
        import base64
        from io import BytesIO

        try:
            img_bytes = base64.b64decode(b64_str)
            return Image.open(BytesIO(img_bytes))
        except Exception as e:
            raise ValueError(f"base64 디코딩 실패: {str(e)}")

    @classmethod
    def _base64_to_pil_batch(cls, b64_list: List[str]) -> List[Image.Image]:
        """base64 문자열 리스트를 PIL Image 리스트로 변환한다.

        디코딩 실패한 항목은 제외한다.
        """
        images = []
        for b64_str in b64_list:
            try:
                images.append(cls._base64_to_pil(b64_str))
            except ValueError:
                continue
        return images
