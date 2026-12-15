# Phase 26: RAG Knowledge Base 구축 및 검색

## 문제
End-to-end 비전 모델이 MAE 19.82에서 정체. 사고유형 체계(434 leaf)를 knowledge base로 구축하고 검색 기반 접근 시도.

## 해결
434개 사고유형을 KB 엔트리로 구축, BM25 + FAISS(ko-sroberta 768차원) 하이브리드 검색 + object/place 메타데이터 필터링. Oracle 쿼리 기준 Recall@3=87.6%, Top-1 MAE=17.07로 프로젝트 최고 성능 기록. 단, GT 메타데이터 사용 전제.

## 관련 파일
- `src/rag/kb_indexer.py`
- `src/rag/retriever.py`
- `configs/knowledge_base.json`
