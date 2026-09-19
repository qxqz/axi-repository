# [실험 11] 260919 - HITL 최적화: GT-Conditioned A/B Head 재설계

## 1. 개요 및 목적 (Why)

### 시도 배경

Phase 10까지의 구조적 분석을 통해 **A/B Head 학습 방식의 근본적 문제**를 확인:

- **현재 Soft Embedding 방식의 한계**:
  - `feat_probs = softmax(logits_A)` → feat_acc 40~50% 수준에서 60% 이상이 오답 확률
  - `f_emb = feat_probs @ embedding.weight` → 오답 feature가 섞인 노이즈 conditioning으로 Head B/C 학습
  - 결과: a_acc/b_acc 20%대 수렴, MAE 27 이하 돌파 불가

- **HITL 구조와의 불일치**:
  - UI에서 사람이 Top-K 중 feature를 선택해도 A/B Head를 재추론하지 않음
  - hierarchy 룩업으로 (a, b) 조합만 보여줌 → Head B/C가 HITL에서 사실상 미활용
  - Head B/C를 HITL 파이프라인에 실질적으로 연결하려면 사람이 고른 feature_id를 명시적으로 넣어 재추론해야 함

### 가설

- **GT-Conditioned 학습**: 학습 시 일정 확률(p=0.8)로 GT feature_id를 Hard Index로 conditioning
  → A/B Head가 "정답 feature 주어졌을 때 a/b를 맞히는" 능력을 제대로 학습
- **Top-K 샘플링 혼합(p=0.2)**: 나머지는 Top-K에서 샘플링한 feature_id로 conditioning
  → 추론 시 오답 feature가 들어올 상황에 대한 robustness 확보
- **추론 시 재추론**: HITL에서 사람이 feature 선택 → 해당 feature_id를 Head B/C에 명시적으로 입력 → a/b progress 재추론
  → Head B/C가 실제로 의미있게 활용됨

기대 효과:
- a_acc/b_acc: 20%대 → **50%+ 이상** 향상 기대
- HITL 선택 후 MAE: 현재 hierarchy 룩업 방식 대비 **더 정교한 a/b 예측** 가능

---

## 2. 주요 변경 사항 (What)

### 2.1 Phase 10 → Phase 11 변경 요약

| 항목 | Phase 10 | Phase 11 |
|------|---------|---------|
| A/B conditioning | Soft Embedding (feat_probs 가중합) | **GT Hard Index (p=0.8) + Top-K 샘플링 (p=0.2)** |
| 추론 시 A/B | argmax feature 기준 1회 추론, 고정 | **사람이 선택한 feature_id로 재추론** |
| HITL 연결 | feature 선택 후 hierarchy 룩업만 | **feature 선택 후 Head B/C 재추론 → a/b 예측** |
| 학습 목표 | feat_top3_recall 최대화 | feat_top3_recall + **a/b_acc 동시 최적화** |
| neg_a_table | (feature, a_progress) 기반 soft MAE | 동일 유지 |

### 2.2 구현 파일 (예정)

| 파일 | 역할 |
|------|------|
| `src/models/slowfast_classifier.py` | conditioning 방식 변경 (GT hard index / Top-K 샘플링 분기) |
| `src/phase11_train.py` | Phase 11 학습 파이프라인 |
| `src/ui/inference.py` | HITL에서 feature 선택 후 Head B/C 재추론 연결 |
| `scripts/phase11_train_car_slurm.sh` | Slurm 제출 스크립트 |

---

## 3. 실험 결과 및 성능 (Results)

### 3.1 Phase 10 최종 결과 (비교 기준)

| 지표 | Phase 10 (Job 141922) | 목표 (Phase 11) |
|------|----------------------|----------------|
| feat_top3_recall | 0.8715 | > 0.90 |
| MAE (end-to-end) | 27.96 | — (2차 지표) |
| a_acc | ~20%대 (추정) | **> 50%** |
| b_acc | ~20%대 (추정) | **> 50%** |
| neg_coverage ±10 (top-3³) | 0.78~0.85 | > 0.85 |

### 3.2 실험 이력

| Job ID | 구분 | 노드 | 결과 | 비고 |
|--------|------|------|------|------|
| ~~142593~~ | Full 학습 | moana-u4 | **취소** | warm-start 경로 오류 (best_feat_top3.pt → phase10_3_best.pt 수정) |
| **142595** | Full 학습 | moana-u4 | 실행 중 | Phase 10-3 best warm-start 정상 확인, GT-Conditioned p=0.8, Soft MAE 비활성 |

---

## 4. 결론 및 향후 계획 (Next Step)

- **전제 조건**: Job 142225 (Phase 10-3) 결과 확인 후 진행
  - feat_top3_recall이 0.90 이상이면 Phase 10 warm-start
  - 개선 없으면 Phase 11 바로 진행
- **성공 기준**:
  - a_acc > 50%
  - feat_top3_recall 유지 (> 85%)
  - HITL 선택 후 neg_coverage ±10 > 90%

---

**상태**: 학습 중 (Job 142595, moana-u4)
**담당자**: Claude Code AI
**마지막 업데이트**: 2026-09-20
