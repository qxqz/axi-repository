# Phase 28: RAG 쿼리 개선

## 문제
Phase 27에서 비전 예측 기반 RAG MAE=40.25, oracle 대비 23pt 격차. 쿼리 품질 개선 필요.

## 해결
Top-K 가중 평균 + feature별 키워드 보강(50%+ 빈도 기반). MAE: 40.25→28.30(enriched). 11pt 개선이지만 oracle(17.07) 대비 여전히 11pt 격차. Phase 14 SlowFast(19.82)가 단독으로 더 나은 성능 → RAG 접근 재평가 필요.

## 관련 파일
- `src/rag/retriever.py` (enrichment 로직)
- `src/rag/eval_e2e.py`
