# Phase 36: InternVL3-8B 텍스트 추출

## 문제
Phase 33 Qwen2.5-VL의 비전 인코더 품질이 낮아 텍스트 서술이 부정확. 더 강력한 VLM으로 교체 필요.

## 해결
OpenGVLab/InternVL3-8B-hf (4bit 양자화, 448→672 해상도)로 교체. 동일 프롬프트 구조 사용. 19,840건 training + validation 추출 완료 (~12초/샘플).

## 관련 파일
- `src/phase36_llava_ov2_extract.py`
- `scripts/phase36_extract_train.sh`
