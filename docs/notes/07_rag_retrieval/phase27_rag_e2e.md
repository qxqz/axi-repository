# Phase 27: RAG End-to-End 파이프라인

## 문제
Phase 26의 MAE=17.07은 GT 메타데이터(oracle) 기준. 실제 비전 모델 예측으로 쿼리를 생성하면 성능 하락 예상.

## 해결
CLIP Stage1(object/place 예측) + SlowFast Stage2(feature top-3 예측) → RAG 검색. MAE=40.25(초기, 버그 포함), full_gt 조건에서도 MAE=34.63 >> oracle 17.07. 비전 모델의 부정확한 예측이 쿼리를 오염시킴.

## 관련 파일
- `src/rag/eval_e2e.py`
- `scripts/phase27_rag_e2e.sh`
