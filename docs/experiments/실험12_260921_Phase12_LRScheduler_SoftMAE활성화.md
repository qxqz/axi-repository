# [실험 12] 260921 - Phase 12: LR Scheduler + Soft MAE 활성화

## 1. 개요 및 목적 (Why)

### 시도 배경

Job 142802 (Phase 11 warm-start, Epoch 26) 분석 결과:
- 26 에폭 동안 best MAE 21.34 → 21.14 (0.2 개선에 그침)
- a/b_acc 0.52~0.55 사이에서 진동 — LR 고정으로 인한 oscillation 판단
- **근본 원인**: backbone warmup 3 epoch 이후 LR이 완전히 고정 → 수렴 불가

### 가설

- **ReduceLROnPlateau**: MAE 기준 patience=5 epoch 개선 없으면 LR × 0.5
  → oscillation 억제, 더 낮은 MAE 수렴 기대
- **Soft MAE 활성화** (w=0.1): feat_acc ≥ 0.65 조건 (Phase 11 기준) 즉시 활성화
  → negligence 직접 supervision 추가로 MAE 개선 가속
- **warm-start**: Phase 11 best_mae.pt (Epoch 20, MAE=21.14)로 시작

기대 효과:
- MAE: 21.14 → **< 20.0** 목표
- a/b_acc: 0.55 ceiling 돌파 → **0.60+** 목표
- LR decay 후 neg_cov10 **> 0.90** 목표

---

## 2. 주요 변경 사항 (What)

### 2.1 Phase 11 → Phase 12 변경 요약

| 항목 | Phase 11 | Phase 12 |
|------|---------|---------|
| LR 스케줄 | backbone warmup(3ep) 후 고정 | **ReduceLROnPlateau** (patience=5, factor=0.5) |
| Soft MAE | 비활성 (w=0.0) | **활성화 (w=0.1, feat_acc≥0.65)** |
| warm-start | Phase 10-3 best_feat_top3.pt | **Phase 11 best_mae.pt (Ep20, MAE=21.14)** |
| 에폭 로그 | - | **head_lr 출력 추가** |
| 체크포인트 | optimizer_state 저장 | **scheduler_state 추가 저장** |

### 2.2 구현 파일

| 파일 | 역할 |
|------|------|
| `src/phase12_train.py` | Phase 12 학습 파이프라인 |
| `scripts/phase12_train_car_slurm.sh` | Slurm 제출 스크립트 |

### 2.3 주요 CONFIG 변경

```python
# LR Scheduler
"scheduler_patience": 5,
"scheduler_factor": 0.5,
"scheduler_min_lr": 1e-6,

# Soft MAE 활성화
"loss_w_soft_mae_max": 0.1,       # 0.0 → 0.1
"soft_mae_min_feat_acc": 0.65,    # 0.40 → 0.65 (Phase 11 수준 기준)

# 체크포인트 경로 변경
"checkpoint_dir": ".../checkpoints/phase12_car",

# warm-start
"resume_ckpt": ".../checkpoints/phase11_car/best_mae.pt",
```

---

## 3. 실험 결과 및 성능 (Results)

### 3.1 Phase 11 최종 결과 (비교 기준)

| 지표 | Phase 11 (Job 142802 Ep20) | 목표 (Phase 12) |
|------|--------------------------|----------------|
| MAE | 21.14 | **< 20.0** |
| feat_top3_recall | 0.9094 | ≥ 0.90 유지 |
| a_acc | 0.5506 | **> 0.60** |
| b_acc | 0.5389 | **> 0.60** |
| neg_coverage ±10 | 0.8870 | **> 0.90** |

### 3.2 Phase 12 v2: Cold-start 재설계 (2026-09-23)

Job 143016 분석 결과, warm-start 체크포인트 포화로 LR Scheduler/Soft MAE 효과 검증 불가 → cold-start로 재설계.

| 항목 | Phase 12 v1 (Job 143016) | Phase 12 v2 (cold-start) |
|------|--------------------------|--------------------------|
| warm-start | Phase 11 Ep20 | **없음 (cold-start)** |
| freeze_epochs | 0 | **3** |
| backbone_warmup_epochs | 3 | **5** |
| lr_head | 3e-4 | **1e-3** |
| epochs | 40 | **60** |
| patience | 10 | **15** |
| scheduler_patience | 5 | **7** |

### 3.3 실험 이력

| Job ID | 구분 | 노드 | 결과 | 비고 |
|--------|------|------|------|------|
| **143016** | Phase 12 첫 제출 (warm-start Phase11 Ep20) | moana-u3 | **완료 (Early Stop Ep19)** | best_epoch=1, MAE=20.96 |
| **143426** | Phase 12 v2 cold-start | moana-u4 | **타임아웃 (Ep30)** | best Ep23: MAE=29.88, feat_acc=0.5602 |
| **143568** | Phase 12 v3 resume (Ep24~) | moana-u4 | **타임아웃 (Ep55 진행 중 중단)** | best Ep41: MAE=28.53, feat_acc=0.6141, LR 2.5e-4까지 decay됨, Soft MAE 미활성 |

### 3.3 Job 143016 상세 결과

| 지표 | Phase 11 (기준) | Phase 12 결과 | 목표 | 달성 여부 |
|------|----------------|--------------|------|----------|
| MAE | 21.14 | **20.96** | < 20.0 | ❌ 미달 (0.96 차이) |
| feat_top3_recall | 0.9094 | **0.9025** | ≥ 0.90 유지 | ✅ |
| a_acc | 0.5506 | **0.5458** | > 0.60 | ❌ |
| b_acc | 0.5389 | **0.5341** | > 0.60 | ❌ |
| neg_cov10 | 0.8870 | **0.8721** | > 0.90 | ❌ |
| feat_acc | — | **0.7106** | — | — |
| a_acc_oracle | — | **0.7340** | — | — |
| b_acc_oracle | — | **0.7036** | — | — |
| within_10 | — | **0.6445** | — | — |
| within_20 | — | **0.7111** | — | — |

- **최종 로그**: Epoch 19에서 Early Stop (patience=10 소진)
- **best_epoch=1**: warm-start 직후 Epoch 1이 best → 이후 지속 악화
- **출력 파일**:
  - `outputs/phase12_car_eval.json`
  - `outputs/phase12_car_history.json`

---

## 4. 결론 및 향후 계획 (Next Step)

### 4.1 핵심 문제 분석

**best_epoch=1이 가장 치명적인 신호**:  
warm-start 이후 Epoch 1에서 peak, 이후 19 epoch 동안 계속 저하 → **Phase 11 체크포인트가 이미 과적합/포화 상태**임을 시사.

| 항목 | 분석 |
|------|------|
| LR Scheduler 효과 | head_lr=1.50e-04 (Epoch 19까지 거의 감소 안 함) → patience=5 조건이 충족되지 않거나 LR decay가 너무 늦게 작동 |
| Soft MAE 활성화 | feat_acc=0.70 (≥0.65 조건 달성) → 활성화됐지만 MAE 개선 효과 미미 |
| a/b_acc 변화 | Phase 11 대비 오히려 미세 하락 (0.55→0.54) → oscillation 해소 안 됨 |
| neg_cov10 하락 | 0.8870 → 0.8721, Phase 10-3 수준으로 후퇴 |

### 4.2 가설 검증 결과

- **ReduceLROnPlateau 가설**: ❌ **효과 미검증** — warm-start 직후 악화로 LR decay 기회 없이 early stop
- **Soft MAE 가설**: ❌ **효과 미검증** — feat_acc는 달성했으나 MAE 개선 미미
- **근본 원인 재검토**: Phase 11 best_mae.pt 자체가 포화 상태일 가능성

### 4.3 Phase 12 cold-start (v2/v3) 최종 분석 (2026-09-25)

| Job | Epoch 범위 | best MAE | feat_acc 최고 | Soft MAE | LR 최종 |
|-----|-----------|----------|--------------|----------|---------|
| 143426 (v2) | Ep1~30 | 29.88 (Ep23) | 0.5885 | 미활성 | 1e-3 |
| 143568 (v3) | Ep24~55 | **28.53 (Ep41)** | 0.6237 | 미활성 | 2.5e-4 |

- **cold-start 결론**: feat_acc 0.65 벽 돌파 실패 → Soft MAE 60 에폭 내내 미활성
- LR이 2.5e-4까지 내려갔으나 MAE 28대 정체 → 이 체크포인트에서 더 이상 개선 불가 판단

### 4.4 다음 실험 방향 → Phase 13 확정

**Phase 10-3 best_feat_top3.pt에서 warm-start** (2026-09-25 확정):
- 출발점: feat_acc=66.2%, MAE=23.70 → Soft MAE 즉시 활성화 가능
- Phase 11/12 포화 체크포인트를 모두 우회
- Phase 12 설정(LR Scheduler, GT-conditioning) 그대로 적용
- 스크립트: `scripts/phase12_train_car_slurm.sh` (job명: phase13-car)

---

**상태**: cold-start 실험 종료, Phase 13으로 전환
**담당자**: Claude Code AI
**마지막 업데이트**: 2026-09-25
