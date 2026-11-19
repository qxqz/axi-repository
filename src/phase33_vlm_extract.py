"""Phase 33: 양자화 VLM으로 사고 영상 → 구조화 텍스트 추출.

Qwen2.5-VL-7B-Instruct (4bit 양자화)로 dashcam 비디오 프레임을 분석해
사고 상황을 structured text description으로 변환한다.

TrafficRAG 방식 참고:
  - 장면 배경 (scene_background)
  - 참여자 정보 (participants)
  - 행동 시퀀스 (action_sequence)
  - 과실 단서 (fault_clues)

사용법:
    python phase33_vlm_extract.py \
        --config configs/base.yaml \
        --split Training \
        --output-dir /local_datasets/cyclamen/202609/phase33 \
        --max-samples 100 \
        --num-frames 8
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from data.dataset_loader import AccidentSample, load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# 사고 상황 추출용 프롬프트 (v2 — 품질 개선)
# 개선점: 한국어 강제, 차량 수 제한, 프롬프트 누출 방지, few-shot 예시
SYSTEM_PROMPT = """당신은 블랙박스 영상 사고 분석 전문가입니다.
반드시 한국어로만 응답하세요. 중국어(汉字)를 절대 사용하지 마세요.
You MUST respond ONLY in Korean. Never output Chinese characters.

규칙:
1. 영상에 실제로 보이는 것만 서술하세요. 추측하지 마세요.
2. 사고 당사자는 "자차"(블랙박스 장착 차량)와 "상대차" 2대뿐입니다. 제3의 차량을 만들어내지 마세요.
3. JSON만 출력하세요. 다른 설명이나 지시문 반복 없이 JSON 블록 하나만 출력하세요.
4. 각 필드는 1~3문장으로 간결하게 작성하세요. 같은 내용을 반복하지 마세요."""

USER_PROMPT = """블랙박스 영상 프레임을 보고 아래 JSON 형식으로 사고 정보를 추출하세요.

출력 형식:
```json
{
  "scene_background": "도로 유형, 날씨, 시간대, 차선 수, 신호등 유무",
  "participants": "자차와 상대차의 종류, 위치, 진행 방향",
  "action_sequence": "시간순 행동: 1단계→2단계→3단계 (3~5단계)",
  "fault_clues": "영상에서 관찰된 구체적 과실 단서",
  "accident_type": "사고 유형",
  "severity": "low / medium / high"
}
```

예시 (참고용):
```json
{
  "scene_background": "편도 2차선 도심 도로, 맑은 낮, 신호등 있는 교차로",
  "participants": "자차(직진 중 승용차), 상대차(좌측에서 좌회전하는 SUV)",
  "action_sequence": "1. 자차가 녹색 신호에 직진 2. 상대차가 맞은편에서 비보호 좌회전 시도 3. 자차 전방에서 상대차와 측면 충돌",
  "fault_clues": "상대차의 비보호 좌회전 시 직진 차량 우선권 미양보",
  "accident_type": "교차로 측면충돌",
  "severity": "medium"
}
```

JSON만 출력하세요:"""


def postprocess_description(desc: Dict) -> Dict:
    """VLM 출력 후처리: 중국어 제거, 반복 감지, 프롬프트 누출 제거.

    Args:
        desc: VLM이 생성한 description dict.

    Returns:
        정제된 dict. 심각한 품질 이슈 시 'quality_flags' 키 추가.
    """
    import re

    if desc is None or desc.get("parse_error"):
        return desc

    flags = []

    # 프롬프트 누출 패턴 (지시문이 응답에 포함된 경우)
    leak_patterns = [
        "시간순으로 설명",
        "어떤 차가 어떤 행동",
        "과실 판단의 단서가 되는",
        "JSON 형식으로",
        "블랙박스 영상 프레임을 보고",
    ]

    for key, value in desc.items():
        if not isinstance(value, str):
            continue

        original = value

        # 1. 중국어 문자 제거 (한자 범위 U+4E00-U+9FFF)
        cleaned = re.sub(r"[\u4e00-\u9fff]+", "", value)
        if cleaned != value:
            flags.append(f"chinese_removed:{key}")
            value = cleaned

        # 2. 프롬프트 누출 제거
        for pattern in leak_patterns:
            if pattern in value:
                # 해당 문장 전체 제거
                sentences = re.split(r"[.。]", value)
                sentences = [s for s in sentences if pattern not in s]
                value = ". ".join(s.strip() for s in sentences if s.strip())
                flags.append(f"prompt_leak:{key}")
                break

        # 3. 반복 문장 감지 및 제거
        sentences = [s.strip() for s in re.split(r"[.。\n]", value) if s.strip()]
        if len(sentences) >= 3:
            from collections import Counter
            counts = Counter(sentences)
            repeated = [s for s, c in counts.items() if c >= 3]
            if repeated:
                # 중복 문장은 1번만 남기기
                seen = set()
                deduped = []
                for s in sentences:
                    if s in repeated:
                        if s not in seen:
                            deduped.append(s)
                            seen.add(s)
                    else:
                        deduped.append(s)
                value = ". ".join(deduped)
                flags.append(f"repetition:{key}")

        desc[key] = value.strip()

    if flags:
        desc["quality_flags"] = flags

    return desc


def extract_frames(
    video_path: str,
    num_frames: int = 8,
    target_size: tuple = (448, 448),
) -> Optional[List[np.ndarray]]:
    """비디오에서 균등 간격으로 프레임 추출.

    Args:
        video_path: 비디오 파일 경로.
        num_frames: 추출할 프레임 수.
        target_size: 리사이즈 크기 (width, height).

    Returns:
        RGB ndarray 리스트 또는 실패 시 None.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.warning(f"비디오 열기 실패: {video_path}")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < num_frames:
        logger.warning(f"프레임 부족: {video_path} ({total_frames} < {num_frames})")
        cap.release()
        return None

    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.resize(frame, target_size)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    if len(frames) < num_frames:
        logger.warning(f"프레임 읽기 불완전: {video_path} ({len(frames)}/{num_frames})")
        return None

    return frames


def load_vlm_model(
    model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    use_4bit: bool = True,
) -> tuple:
    """양자화 VLM 모델 로드.

    Args:
        model_name: HuggingFace 모델 ID.
        use_4bit: 4bit 양자화 사용 여부.

    Returns:
        (model, processor) 튜플.
    """
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    logger.info(f"모델 로딩: {model_name} (4bit={use_4bit})")

    load_kwargs = {
        "torch_dtype": torch.float16,
        "device_map": "auto",
    }

    if use_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name, **load_kwargs
    )
    processor = AutoProcessor.from_pretrained(model_name)

    # GPU 메모리 사용량 로깅
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        logger.info(f"GPU 메모리 사용량: {allocated:.1f} GB")

    return model, processor


def build_messages(frames: List[np.ndarray]) -> list:
    """Qwen2.5-VL 형식의 메시지 구성.

    Args:
        frames: RGB ndarray 리스트.

    Returns:
        Qwen2.5-VL chat 형식 메시지.
    """
    from PIL import Image

    # 프레임을 PIL Image로 변환
    image_content = []
    for frame in frames:
        image_content.append({
            "type": "image",
            "image": Image.fromarray(frame),
        })

    # 텍스트 프롬프트 추가
    image_content.append({
        "type": "text",
        "text": USER_PROMPT,
    })

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": image_content},
    ]
    return messages


def extract_description(
    model,
    processor,
    frames: List[np.ndarray],
    max_new_tokens: int = 1024,
) -> Optional[Dict]:
    """VLM으로 사고 설명 추출.

    Args:
        model: VLM 모델.
        processor: 프로세서.
        frames: RGB 프레임 리스트.
        max_new_tokens: 최대 생성 토큰 수.

    Returns:
        파싱된 JSON dict 또는 실패 시 None.
    """
    messages = build_messages(frames)

    # 프로세서로 입력 변환
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    # 이미지 목록 추출
    from PIL import Image
    images = [
        Image.fromarray(f) for f in frames
    ]

    inputs = processor(
        text=[text],
        images=images,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=30,
            repetition_penalty=1.1,
        )

    # 입력 부분 제거하고 생성된 부분만 디코딩
    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(
        generated_ids, skip_special_tokens=True
    )[0].strip()

    # JSON 파싱 시도
    try:
        # ```json ... ``` 블록 처리
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            response = response.split("```")[1].split("```")[0].strip()

        result = json.loads(response)
        return result
    except json.JSONDecodeError:
        logger.warning(f"JSON 파싱 실패, raw 텍스트로 저장")
        return {"raw_response": response, "parse_error": True}


def main() -> None:
    """Phase 33 메인 실행."""
    parser = argparse.ArgumentParser(description="Phase 33: VLM 사고 텍스트 추출")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--split", type=str, default="Training")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="처리할 최대 샘플 수 (0=전체)")
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--model-name", type=str,
                        default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--no-4bit", action="store_true",
                        help="4bit 양자화 비활성화")
    parser.add_argument("--resume", action="store_true",
                        help="이미 추출된 샘플 건너뛰기")
    args = parser.parse_args()

    # 설정 로드
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 출력 디렉토리
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"descriptions_{args.split.lower()}.jsonl"

    # 이미 처리된 샘플 로드 (resume 모드)
    done_set = set()
    if args.resume and output_file.exists():
        with open(output_file, "r", encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                done_set.add(entry["video_name"])
        logger.info(f"Resume 모드: {len(done_set)}개 샘플 이미 처리됨")

    # 데이터셋 로드
    logger.info(f"데이터셋 로드: {args.split}")
    samples = load_dataset(
        data_root=config["dataset"]["root"],
        split=args.split,
        exclude_list=config["dataset"].get("exclude_list"),
    )
    logger.info(f"전체 샘플: {len(samples)}개")

    if args.max_samples > 0:
        samples = samples[:args.max_samples]
        logger.info(f"처리 대상: {len(samples)}개 (max_samples={args.max_samples})")

    # 모델 로드
    model, processor = load_vlm_model(
        model_name=args.model_name,
        use_4bit=not args.no_4bit,
    )

    # 추출 루프
    success_count = 0
    fail_count = 0
    start_time = time.time()

    with open(output_file, "a", encoding="utf-8") as fout:
        for i, sample in enumerate(samples):
            if sample.video_name in done_set:
                continue

            # 프레임 추출
            frames = extract_frames(
                sample.video_path,
                num_frames=args.num_frames,
            )
            if frames is None:
                fail_count += 1
                continue

            # VLM 추출 + 후처리
            try:
                description = extract_description(model, processor, frames)
                description = postprocess_description(description)
            except Exception as e:
                logger.error(f"[{i+1}] {sample.video_name} 추출 실패: {e}")
                fail_count += 1
                continue

            # 결과 저장
            entry = {
                "video_name": sample.video_name,
                "negligence_rate_a": sample.negligence_rate_a,
                "negligence_rate_b": sample.negligence_rate_b,
                "description": description,
            }
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fout.flush()
            success_count += 1

            # 진행 상황
            elapsed = time.time() - start_time
            rate = (success_count + fail_count) / elapsed * 3600
            if (i + 1) % 10 == 0:
                logger.info(
                    f"[{i+1}/{len(samples)}] "
                    f"성공={success_count} 실패={fail_count} "
                    f"속도={rate:.0f}샘플/h"
                )

    elapsed = time.time() - start_time
    logger.info(
        f"완료: 성공={success_count} 실패={fail_count} "
        f"소요={elapsed/3600:.1f}h"
    )
    logger.info(f"출력: {output_file}")


if __name__ == "__main__":
    main()
