# [실험31] 261111 - Phase 31: VideoMAE 백본 교체

## 1. 개요 및 목적 (Why)

- **시도 배경**: Phase 14(SlowFast, MAE=19.82)가 여전히 최고 성능. Phase 25(+Trajectory, 19.84), Phase 30(+EgoTraj, 20.86) 모두 backbone 한계를 넘지 못함. Backbone 자체의 시각적 표현력이 병목.
- **가설**: SlowFast(ResNet-50 기반, ImageNet pretrain) → VideoMAE ViT-B(Kinetics-400 self-supervised pretrain)으로 교체하면, 시공간 표현력 향상으로 feat_acc/a_acc 개선 → MAE 19.82 이하 달성.
- **기준선**:
  - Phase 14 SlowFast: MAE=19.82, feat_acc=0.6286
  - Phase 30 SlowFast+EgoTraj: MAE=20.86, feat_acc=0.6256

## 2. 주요 변경 사항 (What)

### 모델 변경
- **백본**: SlowFast(ResNet-50, 2304-dim) → VideoMAE ViT-B (`MCG-NJU/videomae-base`, 768-dim)
- **입력**: slow(8f, 224) + fast(32f, 96) → 단일 16프레임 224×224
- **Trajectory encoder**: 없음 (순수 backbone 효과만 측정)
- **Spatial feature(24-dim)**: 유지

### 학습 설정 (Phase 14 대비)

| 항목 | Phase 14 (SlowFast) | Phase 31 (VideoMAE) |
|------|---------------------|---------------------|
| visual_dim | 2304 | 768 |
| 입력 | slow(8f)+fast(32f) | 16프레임 단일 |
| lr_head | 3e-4 | **5e-4** |
| lr_backbone | 1e-5 | **5e-6** |
| freeze_epochs | 5 | 5 |
| backbone_warmup | 3 | **5** |

### warm-start 전략
- Phase 14 `best_mae.pt`에서 헤드 가중치 부분 재사용
- backbone: VideoMAE pretrained 사용 (SlowFast 가중치 무시)
- optimizer/scheduler: cold start

### 사용 스크립트
- 학습: `src/phase17_train.py --exp_name phase31`
- Slurm: `scripts/phase31_train_slurm.sh`

## 3. 실험 결과 및 성능 (Results)

### Job 제출 기록

| Job ID | 구분 | 제출일 | 결과 | 비고 |
|--------|------|--------|------|------|
| 218940 | phase31 warm-start | 2026-11-11 | 시간초과(ep22) | Best MAE=21.45(ep17), feat_acc=0.640(ep21) |
| 219323 | phase31 resume | 2026-11-12 | 시간초과(ep22) | Best MAE=20.64(ep21), feat_acc=0.667(ep21), soft_mae 활성화 직후 중단 |
| 219768 | phase31 resume2 | 2026-11-14 | 실행 중 | ep22~60, best_feat_acc.pt에서 resume, soft_mae 활성화 상태 |

### 주요 지표 (Job 218940, epoch 1~21)

| Epoch | MAE | feat_acc | a_acc | b_acc | loss |
|-------|------|----------|-------|-------|------|
| 1 | 27.62 | 0.577 | 0.394 | 0.333 | 0.136 |
| 2 | **24.00** | 0.553 | 0.382 | 0.342 | 0.090 |
| 10 | **23.70** | 0.576 | 0.441 | 0.402 | 0.059 |
| 17 | **21.45** | 0.635 | 0.491 | 0.482 | 0.029 |
| 18 | 21.86 | 0.632 | 0.487 | 0.473 | 0.025 |
| 21 | 25.32 | **0.640** | 0.494 | 0.448 | 0.020 |

- **Best MAE**: 21.45 (epoch 17) — Phase 14(19.82) 대비 아직 미달
- **feat_acc**: 0.640 (epoch 21) — Phase 14(0.629) 소폭 상회
- loss 꾸준히 감소 중, 수렴 전 중단됨

### Job 219323 결과 (epoch 21 resume → epoch 22 중단)

| Epoch | MAE | feat_acc | a_acc | b_acc | loss |
|-------|------|----------|-------|-------|------|
| 21 | **20.64** | **0.6673** | 0.5429 | 0.5120 | 0.0102 |

- **Best MAE**: 20.64 (epoch 21) — Phase 14(19.82) 근접
- **feat_acc**: 0.6673 — Phase 14(0.629) 확실히 상회
- epoch 22에서 soft_mae curriculum 활성화 → loss 급등(0.01→0.13), 시간초과 중단

## 4. 결론 및 향후 계획 (Next Step)

- **가설 검증 결과**: (진행 중 — Job 219323 resume)
- MAE 불안정(17→21 epoch 사이 진동) — 수렴에 더 많은 epoch 필요
- feat_acc는 Phase 14 수준 도달, backbone 표현력 자체는 유사
- **성공 시 (MAE < 19.82)**: Phase 32 — VideoMAE + Ego Trajectory 결합
- **실패 시**: VideoMAE-large, InternVideo2, 또는 V-JEPA2 시도
