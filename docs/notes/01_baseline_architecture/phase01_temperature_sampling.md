# Phase 1: Temperature Sampling 파이프라인

## 문제
AIHUB 사고 데이터에서 사고 설명(description)을 생성할 때 단일 출력만 나와 다양성이 부족.

## 해결
Temperature Sampling(T=0.7~1.2)으로 동일 입력에서 다양한 description을 생성하는 파이프라인 구축. Qwen2.5-0.5B 모델 사용 (로컬 추론). `src/models/llm_client.py`는 Claude/OpenAI API를 통한 대안 구현으로, 별도 실험용.

## 관련 파일
- `src/phase1_generate_descriptions.py`
- `scripts/phase1_slurm.sh`
- `src/models/llm_client.py` (API 대안 클라이언트)
