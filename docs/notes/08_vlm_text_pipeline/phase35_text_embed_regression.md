# Phase 35: VLM 텍스트 임베딩 → MLP/RAG 회귀

## 문제
Phase 33에서 추출한 Qwen2.5-VL 텍스트를 활용해 과실비율을 추정할 수 있는지 검증.

## 해결
두 가지 접근 시도:
- **Phase 35a** (MLP): paraphrase-multilingual-MiniLM 384차원 임베딩 → MLP(384→512→256→128→neg) 회귀. MAE=26.89.
- **Phase 35b** (RAG): FAISS dense + BM25 하이브리드 검색. 3개 임베딩 모델(MiniLM, BGE-M3, E5-Large) 비교. MAE=27.17.

텍스트 단독으로는 비전 모델(19.82) 대비 열등.

## 관련 파일
- `src/phase35_train_text.py`
- `src/phase35b_rag_retrieval.py`
