# [실험26] 261101 - Phase 26 RAG 기반 과실비율 검색

## 1. 개요 및 목적 (Why)
- **시도 배경**: Phase 14(MAE=19.82) 이후 11회 연속 실패. 영상 feature만으로는 한계 확인. TrafficRAG(MAE=5.48) 논문에서 법률 KB + RAG 검색이 핵심임을 확인.
- **가설**: 434개 사고유형 기준표를 구조화된 KB로 변환하고, BM25+Dense 하이브리드 검색으로 정확한 유형을 찾으면 과실비율 정확도가 대폭 향상될 것.

## 2. 주요 변경 사항 (What)
- **새 모듈**:
  - `src/rag/kb_indexer.py`: BM25(rank_bm25) + FAISS dense(ko-sroberta) 듀얼 인덱스
  - `src/rag/retriever.py`: 메타데이터 필터링(object+place) + 가중합 하이브리드 검색
  - `src/rag/eval_retrieval.py`: Leave-One-Out Recall@K + Top-1 MAE 평가
- **KB 데이터**: `configs/knowledge_base.json` (434건, `scripts/build_kb.py`로 생성)
- **Dense 모델**: `jhgan/ko-sroberta-multitask` (한국어 sentence-transformers)
- **가중치**: BM25=0.4, Dense=0.6

## 3. Job 기록

### Job 152375 (2026-11-01)
- **스크립트**: `scripts/phase26_build_index.sh`
- **노드**: moana-u3
- **작업**: 인덱스 빌드 + Leave-One-Out 검색 평가
- **로그**: `logs/152375-phase26-rag-index.out`
- **상태**: ❌ 실패 — bare repo에서 `git pull` 실패, 파일 없음

### Job 152377 (2026-11-01)
- **스크립트**: `scripts/phase26_build_index.sh` (working_dir 경로 수정)
- **노드**: moana-u3
- **작업**: 인덱스 빌드 + Leave-One-Out 검색 평가
- **로그**: `logs/152377-phase26-rag-index.out`
- **소요시간**: 2분 4초
- **상태**: ✅ 완료

## 4. 실험 결과 및 성능 (Results)

### 메타데이터 필터 ON (object+place 필터링)
| Metric | 값 |
|--------|-----|
| Recall@1 | 232/434 = **53.5%** |
| Recall@3 | 380/434 = **87.6%** |
| Recall@5 | 419/434 = **96.5%** |
| Recall@10 | 434/434 = **100.0%** |
| **Top-1 MAE** | **17.07** |

### 메타데이터 필터 OFF
| Metric | 값 |
|--------|-----|
| Recall@1 | 163/434 = 37.6% |
| Recall@3 | 281/434 = 64.7% |
| Recall@5 | 335/434 = 77.2% |
| Recall@10 | 391/434 = 90.1% |
| Top-1 MAE | 19.14 |

### 비교
- Phase 14 (기존 최고): MAE = 19.82
- **Phase 26 RAG Top-1: MAE = 17.07 (−2.75 개선, 신기록)**
- 단, 이번 평가는 KB Leave-One-Out (Oracle 쿼리) → 검색 품질 상한선

## 5. 결론 및 향후 계획 (Next Step)
- **가설 검증**: ✅ 성공 — 메타데이터 필터 + 하이브리드 검색으로 Recall@5=96.5%, MAE=17.07
- **시사점**: 메타데이터 필터가 핵심 (+15.9%p Recall@1, −2.07 MAE). KB 구조화가 유효
- **다음 단계**: SlowFast Stage 1 예측 → 쿼리 생성 → 실제 비디오 기반 RAG 파이프라인 End-to-End 평가
