# Phase 33: Qwen2.5-VL-7B 텍스트 추출

## 문제
비전 모델 단독으로 MAE 19.82 plateau. 영상을 자연어로 서술한 뒤 텍스트 기반 추론을 시도하는 새로운 접근.

## 해결
Qwen2.5-VL-7B-Instruct (4bit 양자화)로 8프레임 샘플링 → 구조화 텍스트(장면/차량/행동/과실) 추출. 17,641건 추출 완료 (233 samples/hr). 추출 품질은 후속 Phase에서 평가.

## 관련 파일
- `src/phase33_vlm_extract.py`
- `scripts/phase33_vlm_extract.sh`
