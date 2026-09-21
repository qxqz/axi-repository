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

### 3.2 실험 이력

| Job ID | 구분 | 노드 | 결과 | 비고 |
|--------|------|------|------|------|
| — | — | — | — | 제출 예정 |

---

## 4. 결론 및 향후 계획 (Next Step)

- **성공 기준**:
  - MAE < 20.0
  - a_acc > 0.60
  - feat_top3_recall ≥ 0.90 유지
- **다음 작업**: Job 제출 후 Epoch 10 시점 중간 확인

---

**상태**: 구현 완료, Slurm 제출 대기
**담당자**: Claude Code AI
**마지막 업데이트**: 2026-09-21
