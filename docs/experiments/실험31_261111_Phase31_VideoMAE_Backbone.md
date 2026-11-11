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
| (대기) | phase31 warm-start | 2026-11-11 | 대기 | Phase14 헤드 재사용, VideoMAE backbone |

### 주요 지표 (Metrics)

(실험 결과 대기 중)

### 초기 수렴 판단 기준 (Ep 1~10)

| 지표 | 정상 수렴 기준 | 비고 |
|------|--------------|------|
| MAE Ep10 | < 22 | SlowFast Phase14 초반 대비 |
| feat_acc Ep10 | > 0.55 | VideoMAE 표현력 기여 확인 |
| loss | 안정적 감소 | Phase 16 진동 해소 여부 |

## 4. 결론 및 향후 계획 (Next Step)

- **가설 검증 결과**: (대기 중)
- **성공 시 (MAE < 19.82)**: Phase 32 — VideoMAE + Ego Trajectory 결합
- **실패 시**: VideoMAE-large, InternVideo2, 또는 V-JEPA2 시도
