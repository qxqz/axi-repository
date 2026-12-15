# Phase 37: InternVL3 텍스트 → MLP/RAG 회귀

## 문제
Phase 35에서 Qwen 텍스트 기반 MAE=26~27. InternVL3의 더 나은 텍스트로 개선 가능성 검증.

## 해결
Phase 35와 동일한 MLP/RAG 코드에 InternVL3 추출 텍스트를 입력. Job 228233(MLP), Job 228234(RAG) 제출. 최종 결과 확인 중.

## 관련 파일
- `src/phase35_train_text.py` (재활용)
- `src/phase35b_rag_retrieval.py` (재활용)
- `scripts/phase37a_mlp_slurm.sh`
- `scripts/phase37b_rag_slurm.sh`
