# [실험28] 261104 - Phase 28 RAG 쿼리 보강 (Top-K 가중평균 + Feature 키워드)

## 1. 개요 및 목적 (Why)
- **시도 배경**: Phase 27 E2E에서 full_gt(GT 메타데이터)로도 MAE=34.63. Phase 26 Oracle MAE=17.07과의 gap은 쿼리 품질 차이.
  - Phase 26: feature + signal + action + timing 키워드로 풍부한 쿼리
  - Phase 27: object + place + feature 이름만으로 빈약한 쿼리
  - 같은 feature에 평균 4.1개 KB 엔트리, 71%가 다중 엔트리 → feature만으로 구분 불가
- **가설**: (1) Top-K 가중 평균으로 극단값 완화, (2) feature별 KB parsed 키워드 보강으로 검색 품질 개선 → MAE 대폭 개선

## 2. 주요 변경 사항 (What)
- **`src/rag/retriever.py`**:
  - `_build_feature_keyword_map()`: KB 로드 시 feature별 공통(50%+ 출현) parsed 키워드 사전 구축
  - `search_from_predictions()`: `enrich_query` (키워드 보강), `aggregate` (top1/weighted_avg) 옵션 추가
- **`src/rag/eval_e2e.py`**:
  - `--enrich_query`, `--aggregate` CLI 인자 추가
  - evaluate_e2e()에 enrich_query, aggregate 파라미터 전달
- **`scripts/phase28_rag_enrich.sh`**: 5가지 ablation 조합 실행

## 3. Job 기록

### Job ??? (2026-11-04)
- **스크립트**: `scripts/phase28_rag_enrich.sh`
- **노드**: moana-u3
- **작업**: 5가지 조합 ablation (baseline / weighted_avg / enrich / both / full_gt+both)
- **로그**: `logs/???-phase28-rag-enrich.out`
- **상태**: 대기 중

## 4. 실험 결과 및 성능 (Results)

| 모드 | enrich | aggregate | MAE(avg) | 비고 |
|------|--------|-----------|----------|------|
| none | ✗ | top1 | 40.25 | Phase 27 baseline |
| none | ✗ | weighted_avg | — | |
| none | ✓ | top1 | — | |
| none | ✓ | weighted_avg | — | |
| full_gt | ✓ | weighted_avg | — | 상한선 |
| Phase 14 | — | — | 19.82 | SlowFast only |
| Phase 26 Oracle | — | — | 17.07 | KB Leave-One-Out |

## 5. 결론 및 향후 계획 (Next Step)
- 가중 평균과 키워드 보강의 효과 정량화
- full_gt+both가 Oracle(17.07)에 근접하면 → vision 개선으로 포커스 이동
- 그래도 gap이 크면 → RAG 쿼리 구성 자체를 재설계 필요
