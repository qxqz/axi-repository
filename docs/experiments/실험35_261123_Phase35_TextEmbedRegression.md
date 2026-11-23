# [실험35] 261123 - VLM 텍스트 임베딩 → 과실비율 회귀

## 1. 개요 및 목적 (Why)
- **시도 배경**: Phase 14~32까지 vision backbone(SlowFast, X-CLIP, VideoMAE) 기반 접근이 MAE ~20 한계에 봉착. Phase 33에서 Qwen2.5-VL-7B로 추출한 구조화 텍스트를 활용해 텍스트 기반 과실비율 추정으로 전환.
- **가설**: VLM이 생성한 사고 description을 sentence-transformer로 임베딩하면, 사고 유형·과실 단서를 충분히 인코딩하여 MLP 회귀만으로도 MAE < 20 달성 가능.

## 2. 주요 변경 사항 (What)
- **코드/설정 변경점**:
  - `src/phase35_train_text.py`: 신규 — VLM 텍스트 임베딩 + MLP 회귀 파이프라인
  - 임베딩 모델: `paraphrase-multilingual-MiniLM-L12-v2` (384dim, 다국어)
  - MLP: 384 → 512 → 256 → 128 → (neg_a, neg_b) 각각 회귀
  - Loss: MSE(pred_a, gt_a) + MSE(pred_b, gt_b)
  - Early stopping (patience=20), ReduceLROnPlateau
- **사용한 Slurm 스크립트**: `scripts/phase35_train_text.sh`

## 3. 실험 결과 및 성능 (Results)
- **주요 지표**:
  - 대기 중 (Validation 추출 완료 후 실행 예정)
- **로그/체크포인트 위치**:
  - Slurm Log: `logs/<JOB_ID>-phase35-text-regr.out`
  - Checkpoint: `outputs/checkpoints/phase35/best.pt`
  - 결과 JSON: `outputs/checkpoints/phase35/phase35_result.json`

### Job 제출 기록
| Job ID | 제출 시각 | 스크립트 | 변경 사항 | 로그 |
|--------|----------|---------|----------|------|
| (대기) | - | `scripts/phase35_train_text.sh` | 초기 실행 | - |

## 4. 결론 및 향후 계획 (Next Step)
- **가설 검증 결과**: 대기
- **다음 작업**:
  - Phase 35a 결과 확인 후 하이퍼파라미터 튜닝
  - **TODO: Phase 35b — RAG 기반 유사 사례 검색 (TrafficRAG 방식)**
    - Training 셋 임베딩을 FAISS vector store에 저장
    - Validation 샘플 → top-K 유사 사례 검색 → 과실비율 가중평균
    - TrafficRAG 논문 MAE 5.48 목표
    - 구현 필요: `src/phase35b_rag_retrieval.py`
