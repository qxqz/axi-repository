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
| 223762 | 2026-11-24 | `scripts/phase35_train_text.sh` | 초기 실행 (Training 17,635 + Val 2,205) | `logs/223762-phase35-text-regr.out` |

## Phase 35a 결과 (MLP 회귀)
- **Best Val MAE: 26.89** (epoch 16, early stop epoch 36)
- Train MAE 22.70 vs Val MAE 26.89 → 과적합, MLP 한계
- Phase 14 SlowFast(19.82) 대비 나쁨

---

## Phase 35b: RAG 유사 사례 검색 (TrafficRAG 방식)

### 개요
- MLP 회귀 대신 FAISS dense retrieval → top-K 가중평균
- 3개 임베딩 모델 × 2 텍스트 모드 × 9 K값 × 3 가중방식 = 162 조합 sweep

### Job 제출 기록
| Job ID | 제출 시각 | 스크립트 | 변경 사항 | 로그 |
|--------|----------|---------|----------|------|
| 223766 | 2026-11-24 | `scripts/phase35b_rag.sh` | 초기 실행 (MiniLM+BGE-M3+E5-Large) | `logs/223766-phase35b-rag.out` |

## 4. 결론 및 향후 계획 (Next Step)
- **Phase 35a**: MAE 26.89 — MLP 회귀 한계 확인
- **Phase 35b**: RAG 검색 결과 대기 중
- 다음: 결과에 따라 임베딩 모델/K 최적 조합 확정, 필요시 reranker 추가
