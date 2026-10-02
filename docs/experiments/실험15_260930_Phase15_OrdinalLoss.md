# [실험 15] 260930 - Phase 15: Ordinal Loss + Regression Head 비교 실험

## 1. 개요 및 목적 (Why)

### 시도 배경

Phase 13~14를 거쳐 a/b_acc가 0.55 ceiling에 반복적으로 막힘:
- Phase 13 (gt_hard_prob=0.8): a_acc=0.5325, MAE=20.68
- Phase 14 (gt_hard_prob=1.0): a_acc=0.5485, MAE=19.82 (Ep37, 단 불안정)
- oracle a_acc ≈ 0.71~0.73 → Head B/C 자체의 구조적 학습 signal 부족

**근본 원인 가설**: a/b_progress는 사고 진행 서열(ordinal) 구조를 가지나, CE/FocalLoss는 이 서열을 완전히 무시함. 인접 순위 클래스 간 gradient가 전혀 생성되지 않아 ceiling이 발생.

### 가설

- FocalLoss 단독: 클래스 간 순서 무시 → 예측이 인접 클래스에 떨어져도 CE가 같게 패널티
- Ordinal Loss 추가: 정답 순위 주변에 Gaussian soft-target → 인접 클래스에도 gradient 전달
- **기대 효과**: a_rank_mae 감소 (순위 정확도 향상) → a/b_acc ceiling 돌파 (0.55 → 0.60+)

### 실험 목적 (비교 분석)

| 구분 | 설명 |
|------|------|
| 실험 A (phase15a) | FocalLoss + OrdinalLoss (sigma=1.5, w_ord=0.3) |
| 실험 B (phase15b) | FocalLoss + OrdinalLoss + neg_a Regression Head (w_reg=0.5) |
| 비교 기준 | Phase 14 best (MAE=19.82, a_acc=0.5485) |

---

## 2. 주요 변경 사항 (What)

### 2.1 Phase 14 → Phase 15 변경점

| 항목 | Phase 14 | Phase 15-A (warm) | Phase 15-B (warm) | Phase 15-C (cold) | Phase 15-D (cold) |
|------|----------|-------------------|-------------------|-------------------|-------------------|
| FocalLoss | ✅ | ✅ | ✅ | ✅ | ✅ |
| OrdinalLoss | ❌ | ✅ (sigma=1.5, w=0.3) | ✅ (sigma=1.5, w=0.3) | **✅ (sigma=1.5, w=0.3)** | **✅ (sigma=1.5, w=0.3)** |
| Regression Head | ❌ | ❌ | ✅ (w=0.5) | ❌ | **✅ (w=0.5)** |
| warm-start | Phase10-3 best | Phase14 best_mae.pt | Phase14 best_mae.pt | **없음 (cold start)** | **없음 (cold start)** |
| checkpoint_dir | phase14_car | phase15a_car | phase15b_car | **phase15c_car** | **phase15d_car** |

### 2.2 신규 구현 파일

| 파일 | 역할 |
|------|------|
| `src/models/ordinal_loss.py` | MaskedOrdinalLoss — feature별 유효 클래스 subvector에 Gaussian soft-target |
| `src/phase15_train.py` | Phase 15 학습 스크립트 |
| `scripts/phase15a_train_slurm.sh` | 실험 A Slurm 제출 스크립트 (warm-start) |
| `scripts/phase15b_train_slurm.sh` | 실험 B Slurm 제출 스크립트 (warm-start) |
| `scripts/phase15c_train_slurm.sh` | 실험 C Slurm 제출 스크립트 **(cold start)** |
| `scripts/phase15d_train_slurm.sh` | 실험 D Slurm 제출 스크립트 **(cold start + Regression Head)** |

### 2.3 수정 파일

| 파일 | 변경 내용 |
|------|----------|
| `src/models/slowfast_classifier.py` | `use_regression_head` 옵션 추가 (+25줄, 기존 동작 보존) |

### 2.4 OrdinalLoss 설계

- feature_to_a[fid]에서 유효 클래스 집합 동적 조회
- 유효 클래스를 전역 id 기준으로 정렬 → proxy ordinal 순서
- 정답 순위 주변에 Gaussian soft-target: `exp(-0.5 * ((rank - gt_rank) / sigma)²)`
- 유효 클래스 1개 이하: 건너뜀 (graceful degradation)
- sigma=1.5: 유효 클래스 2~5개짜리 feature에서도 의미있는 gradient

### 2.5 시작 체크포인트

- **경로**: `outputs/checkpoints/phase14_car/best_mae.pt`
- **Phase 14 성능**: Ep37, MAE=19.82, feat_acc=0.7074, a_acc=0.5485
- 실험 B는 head_reg 파라미터만 랜덤 초기화 (strict=False)

---

## 3. 실험 결과 및 성능 (Results)

### 3.1 비교 기준

| 지표 | Phase 14 best (Ep37) | Phase 15 목표 |
|------|---------------------|--------------|
| MAE | 19.82 | ≤ 19.82 (안정적 유지) |
| a_acc | 0.5485 | **> 0.58** |
| feat_top3_recall | 0.8971 | ≥ 0.89 유지 |
| a_rank_mae | — (미측정) | 감소 확인 (ordinal 효과) |

### 3.2 Job 제출 이력

| Job ID | 구분 | 제출일 | 결과 | 비고 |
|--------|------|--------|------|------|
| **144670** | 실험 A (phase15a) — warm | 2026-09-30 | **완료 (실패)** | FocalLoss + OrdinalLoss, 로그: `logs/144670-phase15a-car.out` |
| **145091** | 실험 C (phase15c) — cold | 2026-10-01 | **진행 중** | FocalLoss + OrdinalLoss, cold start, 로그: `logs/145091-phase15c-car.out` |
| **TBD** | 실험 D (phase15d) — cold | 2026-10-01 | 제출 예정 | FocalLoss + OrdinalLoss + Reg Head, cold start |

### 3.3 실험 A (Job 144670) 결과 — warm-start 붕괴 확인

**결론: warm-start 실패.** Phase 14 best (Ep37, MAE=19.82)보다 모든 지표 악화.

| Epoch | MAE | a_acc | feat_acc | a_rank_mae |
|-------|-----|-------|----------|------------|
| 38 | 25.09 | 0.3801 | 0.6514 | 1.061 |
| 41 | 25.60 | 0.4435 | 0.6946 | 0.826 |
| 47 | 22.69 | 0.5005 | 0.6802 | 0.719 |
| **52 (best)** | **21.81** | **0.5101** | **0.6839** | **0.720** |
| 56 | 22.65 | 0.5027 | 0.6743 | 0.713 |
| 60 | 22.88 | 0.4904 | 0.6690 | 0.778 |

**원인 분석**:
- OrdinalLoss(w=0.3) gradient가 FocalLoss에 최적화된 Phase 14 가중치와 방향 충돌 → Ep38~41에서 즉시 붕괴 (MAE=25, a_acc=0.38)
- 회복은 되었으나 Phase 14 best (MAE=19.82, a_acc=0.5485) 미달
- a_rank_mae는 꾸준히 감소 (1.061→0.713): ordinal 학습 자체는 진행됨 — cold start에서 더 충분히 수렴 가능 예상

---

## 4. 결론 및 향후 계획 (Next Step)

*(실험 완료 후 채울 것)*

### 4.1 예상 시나리오

| 시나리오 | 해석 | 다음 액션 |
|----------|------|----------|
| a_rank_mae 감소 + a_acc > 0.58 | Ordinal 효과 확인 | Phase 15 설정으로 fix, sigma/w_ord 튜닝 |
| a_rank_mae 감소하나 a_acc 변화 없음 | 순위 학습은 되나 top-1에 미반영 | sigma 줄여 더 엄격한 ordinal 시도 |
| Ordinal Loss 효과 없음 (0.55 ceiling 지속) | 구조적 bottleneck, ordinal이 아닌 다른 원인 | VideoMAE backbone 교체 또는 Layer 1 전용 처리 |
| 실험 B (Regression Head) > 실험 A | reg head가 ordinal보다 효과적 | Phase 16: Regression 전용 모델 설계 |

### 4.2 미시도 후보 선택지 (Phase 16 이후)

1. **VideoMAE / Video Swin Transformer 백본 교체** — SlowFast 7개 Phase 사용, transformer 미시도
2. **직접 neg_a Regression 전용 모델** — 분류 헤드 완전 제거
3. **해상도/프레임 수 변경** — T_slow=16, T_fast=64 미시도
4. **Layer 1 실패 클래스 전용 보조 모델** — 역주행/추월/합류 feat_acc=0% 클래스 별도 처리
5. **앙상블 추론** — Phase 13/14 체크포인트 softmax 평균

---

**상태**: 실험 A 완료 (실패) → 실험 C (Job 145091) 진행 중
**담당자**: Claude Code AI
**마지막 업데이트**: 2026-10-01
