# [실험37] 261212 - InternVL3 텍스트 기반 MLP/RAG 과실비율 추정

## 1. 개요 및 목적 (Why)
- **시도 배경**: Phase 35에서 Qwen2.5-VL 텍스트로 MLP MAE=26.89, RAG MAE=27.17 기록. Phase 36에서 InternVL3-8B-hf로 더 고품질 텍스트 추출 완료 (19,840건). 텍스트 품질이 개선되면 MAE도 하락할 것으로 기대.
- **가설**: InternVL3의 더 정확한 사고 장면 묘사 → 텍스트 임베딩 품질 향상 → MAE 개선

## 2. 주요 변경 사항 (What)
- **코드 변경 없음**: Phase 35 동일 코드 (`src/phase35_train_text.py`, `src/phase35b_rag_retrieval.py`) 재사용
- **입력 데이터만 교체**: `outputs/phase33_v3/` → `outputs/phase36/` (InternVL3 텍스트)
- **Phase 37a**: MLP 회귀 (`scripts/phase37a_mlp.sh`)
- **Phase 37b**: RAG 유사사례 검색 (`scripts/phase37b_rag.sh`)

## 3. 실험 결과 및 성능 (Results)

### Phase 37a: MLP 회귀
- **Job ID**: 228233
- **제출 시각**: 2026-12-12
- **노드**: moana-u3
- **로그**: `logs/228233-phase37a-mlp.out`
- **결과**: 실행 중

### Phase 37b: RAG 검색
- **Job ID**: 228234
- **제출 시각**: 2026-12-12
- **노드**: moana-u3
- **로그**: `logs/228234-phase37b-rag.out`
- **결과**: 실행 중

### 비교 기준선
| 방식 | Phase 35 (Qwen2.5-VL) | Phase 37 (InternVL3) |
|---|---|---|
| MLP | 26.89 | ? |
| RAG | 27.17 | ? |
| Phase 14 SlowFast (참고) | 19.82 | - |

## 4. 결론 및 향후 계획 (Next Step)
- **가설 검증 결과**: 대기 중
- **다음 작업**: 결과에 따라 텍스트+비전 멀티모달 퓨전 검토
