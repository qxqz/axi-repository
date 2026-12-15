# Phase 1: Temperature Sampling 파이프라인

## 문제
AIHUB 사고 데이터에서 사고 설명(description)을 생성할 때 단일 출력만 나와 다양성이 부족.

## 해결
Temperature Sampling(T=0.7~1.2)으로 동일 입력에서 다양한 description을 생성하는 파이프라인 구축. Qwen2.5-0.5B 모델 사용.

## 관련 파일
- `src/phase1_temperature_sampling.py`
- `scripts/phase1_sampling_slurm.sh`
