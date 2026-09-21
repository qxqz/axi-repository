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
| **142595** | Full 학습 | moana-u4 | **완료(타임아웃)** | Epoch 31까지 진행, best: MAE=20.73/a_acc=0.5453/b_acc=0.5336 (Epoch 28) |
| **142802** | warm-start 재학습 | moana-u4 | **진행 중** (Epoch 12/40) | 142595 best_mae.pt(Epoch 28) warm-start, 2026-09-21 제출, `scripts/phase11_warmstart_slurm.sh` |

### Job 142595 주요 에폭 결과

| Epoch | MAE | feat_top3 | a_acc | b_acc | a_oracle | 비고 |
|-------|-----|-----------|-------|-------|----------|------|
| 1 | 22.90 | 0.9051 | 0.5037 | 0.4781 | 0.7186 | **best feat_top3** |
| 7 | 21.97 | 0.8966 | 0.5304 | 0.4984 | 0.7281 | |
| 17 | 21.71 | 0.8977 | 0.5229 | 0.5080 | 0.7132 | |
| **28** | **20.73** | 0.8966 | **0.5453** | **0.5336** | 0.7175 | **best MAE / best feat_acc** |
| 31 | 22.39 | 0.8923 | 0.5293 | 0.5155 | 0.7068 | 타임아웃 종료 |

- feat_top3 best는 Epoch 1(0.9051) — Phase 10-3(0.9035) 수준 유지
- a/b_acc Phase 10-3(0.488/0.466) 대비 개선 확인 (GT conditioning 효과)
- oracle(0.71~0.73) ≫ standard(0.52~0.54) — HITL 전문가 선택 효과 검증

### Job 142802 전체 결과 (Epoch 26/40, 2026-09-21 기준 — 타임아웃 전 종료)

| Epoch | MAE | feat_acc | a_acc | b_acc | a_oracle | feat_top3 | neg_cov10 |
|-------|-----|----------|-------|-------|----------|-----------|-----------|
| 1 | 21.50 | 0.6983 | 0.5394 | 0.5267 | 0.7292 | 0.9019 | 0.8657 |
| 2 | 21.34 | 0.6962 | 0.5448 | 0.5325 | 0.7361 | 0.8993 | 0.8667 |
| 4 | 21.54 | 0.6994 | 0.5421 | 0.5261 | 0.7292 | 0.9051 | 0.8486 |
| 8 | 21.82 | 0.7074 | 0.5325 | 0.5160 | 0.7170 | 0.8998 | 0.8678 |
| 12 | 22.11 | 0.6956 | 0.5267 | 0.5080 | 0.7010 | 0.9014 | 0.8502 |
| 18 | 22.52 | 0.7004 | 0.5357 | 0.5208 | 0.7122 | **0.9094** | 0.8555 |
| **20** | **21.14** | **0.7074** | **0.5506** | **0.5389** | 0.7148 | 0.8966 | 0.8614 |
| 25 | 22.13 | 0.6967 | 0.5261 | 0.5203 | 0.7281 | 0.8982 | **0.8870** |
| 26 | 22.20 | 0.6951 | 0.5304 | 0.5059 | 0.7154 | 0.9041 | 0.8635 |

**체크포인트 저장 현황 (로그 시각 대조)**:

| 파일 | 저장 시각 | 대응 에폭 | 지표 |
|------|-----------|-----------|------|
| best_feat_acc.pt | Sep 21 07:27 | Epoch 8 | feat_acc=0.7074 |
| best_feat_top3.pt | Sep 21 15:31 | Epoch 18 | feat_top3=0.9094 |
| **best_mae.pt** | Sep 21 17:08 | **Epoch 20** | **MAE=21.14** |
| best_neg_cov10.pt | Sep 21 21:11 | Epoch 25 | neg_cov10=0.8870 |

**결론**:
- 26 에폭 동안 best MAE 21.34 → 21.14 (0.2 개선) — **LR 고정으로 인한 oscillation**이 주원인
- a/b_acc 0.52~0.55 ceiling 확인 — LR Scheduler 없이는 0.60 목표 달성 불가 판단
- **Phase 12 전환 결정**: ReduceLROnPlateau + Soft MAE 활성화로 재도전
- warm-start 기준: `best_mae.pt` (Epoch 20, MAE=21.14)

---

## 4. 결론 및 향후 계획 (Next Step)

- **성공 기준**:
  - a_acc > 50% → **달성 (0.5453)** ✅
  - feat_top3_recall 유지 (> 85%) → **달성 (0.9051)** ✅
  - HITL 선택 후 neg_coverage ±10 > 90% → 미달 (0.86)
- **warm-start 재학습**: best_mae.pt(Epoch 28) 기준으로 추가 학습
  - a/b_acc 0.60 목표 달성 여부 확인
  - feat_top3 0.90 유지 여부 모니터링

---

**상태**: 완료 — Job 142802 Epoch 26에서 타임아웃, Phase 12로 전환
**담당자**: Claude Code AI
**마지막 업데이트**: 2026-09-21
