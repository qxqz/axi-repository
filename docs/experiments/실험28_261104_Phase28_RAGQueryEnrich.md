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

### Job 153033 (2026-11-04)
- **스크립트**: `scripts/phase28_rag_enrich.sh`
- **노드**: moana-u3
- **상태**: ❌ 실패 — `_build_feature_keyword_map`에서 `action=None` TypeError

### Job 153041 (2026-11-04)
- **스크립트**: `scripts/phase28_rag_enrich.sh`
- **노드**: moana-u3
- **작업**: 5가지 조합 ablation (baseline / weighted_avg / enrich / both / full_gt+both)
- **로그**: `logs/153041-phase28-rag-enrich.out`
- **변경사항**: `p.get("action", [])` → `(p.get("action") or [])` None 방어
- **예상 소요**: ~3시간 (5회 × 35분)
- **상태**: ✅ 완료 (2026-11-04 23:57)

## 4. 실험 결과 및 성능 (Results)

| 모드 | enrich | aggregate | MAE(avg) | 비고 |
|------|--------|-----------|----------|------|
| baseline | ✗ | top1 | **40.25** | Phase 27 baseline |
| weighted_avg only | ✗ | weighted_avg | **29.48** | −10.77 |
| enrich only | ✓ | top1 | **28.30** | −11.95 |
| enrich + weighted_avg | ✓ | weighted_avg | **28.33** | 둘 합쳐도 거의 동일 |
| full_gt + both | ✓ | weighted_avg | **27.33** | GT 상한 |
| Phase 14 | — | — | 19.82 | SlowFast only |
| Phase 26 Oracle | — | — | 17.07 | KB Leave-One-Out |

## 5. 결론 및 향후 계획 (Next Step)
- **가설 검증**: 부분 성공 — baseline 40.25 → best 28.30 (−30% 개선)
- **핵심 발견**:
  - weighted_avg와 enrich 각각 ~11pt 개선, 합산 시 추가 효과 미미 (중복 효과)
  - full_gt(27.33) vs vision(28.30~28.33) gap = ~1pt → **vision은 병목 아님**
  - Oracle(17.07) vs full_gt+best(27.33) gap = **10.26** → KB 검색 품질 or 집계 방식이 병목
- **시사점**: enrich/weighted_avg로 얻을 수 있는 개선은 한계. Oracle은 Leave-One-Out이라 자기 자신 제외 유사 케이스 직접 검색 가능하나, E2E는 feature명+키워드로만 검색하므로 근본적 gap 존재
- **다음 작업 후보**:
  1. RAG 검색 쿼리에 Stage1 예측 confidence/분포 정보 추가
  2. KB 엔트리별 fault 값 분산이 큰 feature 분리 처리
  3. SlowFast(Phase14, MAE=19.82)와 RAG(MAE=28.30) 앙상블
  4. Phase 14 SlowFast가 여전히 단독 최고 → RAG 접근 재평가 필요
