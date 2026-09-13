# [실험 08] 260912 - Soft MAE Loss + Backbone Warmup

## 1. 개요 및 목적 (Why)

### 시도 배경
- Phase 7 (SlowFast + 계층적 헤드, Job 140956) 결과: **MAE=31.76** (random baseline 27.0 초과)
  - 원인 1: loss↓/MAE↑ 괴리 — CE 3개 합산 loss가 최종 negligence MAE와 disentangled
  - 원인 2: unfreeze 후 feat_acc 발산 (45%→22%) — backbone lr=1e-4 과다
  - 원인 3: Teacher Forcing train/inference gap — a_acc/b_acc 20~23%에 수렴

### 가설
1. **Soft Embedding** (Teacher Forcing 제거): feat_probs @ embedding.weight로 교체 → a/b_acc +10~15%p 기대
2. **Soft MAE Loss** (λ=0.1): expected_neg_a를 differentiable하게 계산 → loss/MAE 동기화
3. **Backbone Warmup**: unfreeze 후 backbone lr 0→5e-5 점진 증가 → feat_acc 발산 방지

목표: **MAE ≤ 25** (단기), **MAE ≤ 15** (최종)

### 근거
- Soft Embedding: GUMBEL-Softmax / differentiable argmax 계열 기법의 응용
- Soft MAE supervision: neg_a_table을 사전 구성하여 미분 가능한 negligence 추정

---

## 2. 주요 변경 사항 (What)

### 2.1 아키텍처 변경 (Phase 7 → Phase 8)

| 항목 | Phase 7 | Phase 8 |
|------|---------|---------|
| Head B/C conditioning | GT feature_id (teacher forcing) | feat_probs @ embedding.weight (soft) |
| Loss | CE×3 합산 | CE×3 + λ*L1_soft_mae |
| backbone lr | 1e-4 | 5e-5 (절반) |
| freeze_epochs | 5 | 7 |
| backbone warmup | 없음 | unfreeze 후 3 epoch 선형 증가 |
| patience | 5 | 7 |
| epochs | 30 | 40 |

### 2.2 neg_a_table 구성

```
neg_a_table[fid, aid] = mean(negligence_A | feature_id=fid, a_progress_id=aid)
크기: (num_features=61, num_a_progress=180) — density ≈ 1.7%
```

Soft MAE loss:
```
feat_probs = softmax(logits_feature_raw)       # (B, 61)
a_probs = softmax(logits_a_raw)                # (B, 180)
expected_neg_row = feat_probs @ neg_a_table    # (B, 180)
expected_neg_a = (expected_neg_row * a_probs).sum(dim=1)  # (B,)
L_soft = L1(expected_neg_a, gt_neg_a)
```

### 2.3 변경 파일

| 파일 | 역할 |
|------|------|
| `src/models/slowfast_classifier.py` | neg_a_table 추가, soft embedding 도입 |
| `src/phase8_train.py` | 학습 파이프라인 (신규) |
| `src/phase8_eval_breakdown.py` | feature별 spatial/temporal MAE 분석 (신규) |
| `scripts/phase8_train_slurm_debug.sh` | Debug 제출 스크립트 |
| `scripts/phase8_train_slurm.sh` | Full 제출 스크립트 (전체) |
| `scripts/phase8_train_car_slurm.sh` | Full 제출 스크립트 (차대차 전용) |

---

## 3. 실험 결과 및 성능 (Results)

### 3.1 Phase 7 최종 결과 (비교 기준)

| 지표 | Phase 7 결과 | random baseline |
|------|-------------|----------------|
| MAE | **31.76** | 27.0 |
| feat_acc | 42.9% (best epoch 4) | - |
| a_acc | 22.7% | - |
| b_acc | 20.2% | - |
| Best epoch | 4/30 | - |

### 3.2 Phase 8 실험 이력

| Job ID | 구분 | 결과 | 비고 |
|--------|------|------|------|
| 141071 | Debug | 완료 | MAE=31.36, feat_acc=50%, a_acc=40.9% — FutureWarning(hierarchy_index pickle) 확인 |
| 141072 | Debug | 완료 | weights_only=True 수정 확인 — FutureWarning 제거됨 |
| 141073 | Full (전체) | **중단** | best epoch 11(MAE=32.18) — random baseline 초과, epoch 13에서 중단 |
| 141121 | Eval Breakdown | **완료** | feature별 spatial/temporal MAE 분석 완료 (아래 3.3 참고) |
| **141131** | Full (차대차) | **실행 중** | 차대차 전용 9,390샘플, 37-way feature, 로그: `logs/141131-phase8-car-full.out` |

### 3.3 Eval Breakdown 분석 결과 (Job 141121)

**데이터**: val set 2,341샘플 (전체 object 혼합), checkpoint epoch 11 (MAE=32.18)

#### Spatial vs Temporal 비교

| 태그 | n | MAE | feat_acc | a_acc | b_acc | ±10 | ±20 |
|---|---|---|---|---|---|---|---|
| **spatial** | 804 | **19.62** | 56.34% | 22.64% | 20.27% | 46.02% | 68.03% |
| **temporal** | 1,423 | **39.17** | 49.26% | 28.53% | 28.11% | 37.10% | 40.76% |
| mixed | 114 | 33.46 | 1.75% | 2.63% | 14.91% | 38.60% | 39.47% |

→ **spatial/temporal MAE 2배 차이** 확인. 정적 장면은 어느 정도 맞히지만 시간 흐름 상황은 거의 못 맞힘.

#### 잘 맞히는 feature (MAE ≤ 10)

| feature | tag | n | MAE | feat_acc |
|---|---|---|---|---|
| 추돌 | temporal | 53 | 0.75 | 98.11% |
| 주차구역과통로 | spatial | 105 | 2.67 | 99.05% |
| 보도와차도 | spatial | 31 | 2.90 | 100% |
| 자동차횡단보도통과전 | temporal | 12 | 3.33 | 100% |
| 직선도로 | spatial | 19 | 8.42 | 100% |

#### 못 맞히는 feature (MAE ≥ 40, feat_acc=0%)

| feature | tag | n | MAE | feat_acc |
|---|---|---|---|---|
| 역주행사고중앙선침범 | temporal | 69 | 64.78 | 0% |
| 추월사고 | temporal | 76 | 53.82 | 0% |
| 합류 | temporal | 16 | 66.25 | 0% |
| 유턴구역 | spatial | 29 | 44.48 | 0% |

#### 핵심 발견: 두 레이어 문제

**`추돌` vs `추돌사고` 대조:**
- `추돌` (temporal): feat_acc=98%, MAE=0.75 → 충돌 장면 자체는 시각적으로 명확
- `추돌사고` (temporal): feat_acc=95%, MAE=48.39 → **feature는 맞히지만 a/b 행동 구분 실패**

**Layer 1 문제** (feat_acc≈0%): feature 자체를 못 잡음
- 역주행, 추월사고, 합류, 차로감소도로합류 등
- 원인: SlowFast로는 해당 모션 표현력 부족

**Layer 2 문제** (feat_acc 높은데 MAE 높음): feature는 맞히는데 a/b 구분 실패
- 추돌사고 (feat_acc=95%, MAE=48)
- 원인: "어느 차가 A/B냐(선행/후행, 주정차/추돌)" 판단이 시점 정보 없이 불가

---

## 4. 분석 및 전략 전환

### 4.1 object 분포 분석

전체 데이터 object 분포:

| object | 전체 | 필터 후 유효 | feature 수 |
|---|---|---|---|
| 차대차 | 14,093 | 9,390 (80%) | 37개 |
| 차대이륜차 | 1,930 | 1,101 (9%) | 24개 |
| 차대자전거 | 855 | 683 (6%) | 14개 |
| 차대보행자 | 763 | 564 (5%) | 13개 |

object별 feature가 완전 분리되어 있음 → 혼합 학습 시 feature 공간이 오염됨

### 4.2 차대차 전용 전환 결정

- 차대차 9,390샘플 + 37-way feature에 집중
- `filter_valid_samples_v2`에 `object_id` 파라미터 추가
- 나머지 object는 이후 별도 모델 또는 Human-in-the-Loop로 처리

### 4.3 가설 검증

| 가설 | 결과 |
|---|---|
| Soft Embedding → a/b_acc 개선 | **부분 성공** — a_acc 40.9%(debug) 확인, 전체 학습서 23%대 수렴 |
| Soft MAE → loss/MAE 동기화 | **실패** — soft_mae 배치마다 6~53으로 불안정 |
| Backbone Warmup → feat_acc 발산 방지 | **부분 성공** — 발산은 없었으나 MAE 개선 없음 |

---

## 5. 다음 실험 (Next Step)

- **Job 141131** 결과 확인 (차대차 전용 full 학습)
  - 성공 기준: MAE ≤ 27 (random baseline 돌파)
  - 결과 확인 후 eval breakdown 차대차 전용으로 재실행
- Layer 1/2 문제별 개선 방향 탐색
  - Layer 1: optical flow 추가, 더 긴 시퀀스
  - Layer 2: ego vehicle 정보 활용 (블랙박스 = 촬영 차량 = 특정 시점 고정)

---

**상태**: 141131 차대차 Full job 실행 중
**담당자**: Claude Code AI
**마지막 업데이트**: 2026-09-13
