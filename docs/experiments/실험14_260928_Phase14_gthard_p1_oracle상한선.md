# [실험 14] 260928 - Phase 14: gt_hard_prob=1.0 (Oracle 상한선 측정)

## 1. 개요 및 목적 (Why)

### 시도 배경

Phase 13 최종 결과 (Job 143901, Ep55 best MAE=20.68):
- a_acc: 0.5325 ceiling — Phase 11부터 3개 Phase 내내 0.55를 넘지 못함
- oracle a_acc: 0.71 수준으로 안정 → Head capacity 자체는 충분
- **gap 분석 필요**: oracle(GT feature 완벽 알 때)과 실제 추론(feat_probs 가중합) 간의 gap이 어디서 발생하는지 측정

### 가설

- `gt_hard_prob=0.8` 학습 시: 20% 배치는 `topk_sample`(모델 예측 Top-3 랜덤) → Head B/C가 noisy supervision에 노출
- `gt_hard_prob=1.0`: 항상 GT feature로 conditioning → Head B/C가 "완벽한 feature 입력 시" 최대 성능 학습
- **기대 효과**: a_acc ceiling 돌파 (0.55 → 0.60+), gap 정량화

### 실험 목적 (비교 분석)

| 조건 | 설명 |
|------|------|
| Phase 13 (p=0.8) | 80% GT + 20% noisy sample |
| Phase 14 (p=1.0) | 100% GT (이상적 전문가 조건) |

→ 두 결과를 비교하여 `topk_sample` 노이즈가 a_acc에 미치는 실제 영향 측정

---

## 2. 주요 변경 사항 (What)

### 2.1 Phase 13 → Phase 14 변경점

| 항목 | Phase 13 | Phase 14 |
|------|----------|----------|
| `gt_hard_prob` | **0.8** | **1.0** |
| warm-start | Phase 10-3 best | **Phase 13 best_mae.pt (Ep55, MAE=20.68)** |
| checkpoint_dir | phase13_car | **phase14_car** |
| 나머지 설정 | — | 동일 유지 |

### 2.2 사용 파일

| 파일 | 역할 |
|------|------|
| `src/phase12_train.py` | 학습 파이프라인 (gt_hard_prob=1.0) |
| `scripts/phase12_train_car_slurm.sh` | Slurm 제출 스크립트 (job명 phase14-car) |

### 2.3 시작 체크포인트

- **경로**: `outputs/checkpoints/phase10_3_car/phase10_3_best.pt`
- **Phase 10-3 성능**: MAE=23.70, feat_acc=0.662, a_acc=0.488, feat_top3=0.9035
- **Phase 13과 동일한 출발점** — 순수 gt_hard_prob 효과만 비교

---

## 3. 실험 결과 및 성능 (Results)

### 3.1 비교 기준

| 지표 | Phase 10-3 (공통 출발점) | Phase 13 best (p=0.8) | Phase 14 목표 (p=1.0) |
|------|--------------------------|----------------------|----------------------|
| MAE | 23.70 | 20.68 | ≤ 20.68 |
| a_acc | 0.488 | 0.5235 | **> 0.60** |
| feat_top3_recall | 0.9035 | 0.8971 | ≥ 0.89 유지 |
| neg_cov10 | 0.860 | 0.8475 | ≥ 0.84 유지 |

### 3.2 Job 제출 이력

| Job ID | 구분 | 제출일 | 결과 | 비고 |
|--------|------|--------|------|------|
| **TBD** | Phase 14 첫 제출 | 2026-09-28 | 진행 예정 | gt_hard_prob=1.0, Phase13 Ep55 warm-start |

### 3.3 Epoch별 진행 로그

> 결과 업데이트 예정

---

## 4. 결론 및 향후 계획 (Next Step)

> **제출 예정 — 결과 미확정**

### 4.1 예상 시나리오

| 시나리오 | 해석 | 다음 액션 |
|----------|------|----------|
| a_acc 0.60+ 달성 | topk_sample 노이즈가 핵심 원인 → p=1.0이 정답 | Phase 14 설정으로 fix |
| a_acc 0.55 여전히 ceiling | supervision 방식 외 다른 bottleneck 존재 | feature embedding 구조 재검토 |
| MAE 악화 (> 21.5) | gt_hard only로 overfitting 또는 robustness 저하 | p=0.9 등 중간값 탐색 |

---

**상태**: 제출 예정 (2026-09-28)
**담당자**: Claude Code AI
**마지막 업데이트**: 2026-09-28
