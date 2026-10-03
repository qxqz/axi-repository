# [실험17] 261003 - Phase 17: VideoMAE 백본 교체

## 1. 개요 및 목적 (Why)

- **시도 배경**: Phase 10~16 동안 loss 함수(FocalLoss, OrdinalLoss), LR 스케줄링, Spatial Context Feature 등 학습 최적화를 반복했으나 MAE 19~21 plateau 돌파 불가. Phase 16 분석 결과 loss 진동(0.03~0.38)과 feat_acc 포화(0.69~0.70)로 SlowFast 표현력 자체가 병목으로 판단.
- **가설**: SlowFast(ResNet-50 기반, 2304-dim)는 ImageNet pretrain 한계. VideoMAE(ViT-B, self-supervised video pretraining)로 교체하면 더 풍부한 시공간 표현력으로 feat_acc → a_acc → MAE 개선 가능.
- **기준선**: Phase 14 best MAE=19.82, a_acc=0.5485

## 2. 주요 변경 사항 (What)

### 신규 모듈
- **`src/models/videomae_classifier.py`**: `VideoMAEHierarchicalClassifier`
  - 백본: `MCG-NJU/videomae-base` (ViT-B, 86M, Kinetics-400 self-supervised pretraining)
  - `encode_visual()`: `(B, 16, 3, 224, 224)` → `last_hidden_state.mean(dim=1)` → `(B, 768)`
  - Head A 입력: `768 + 32(group_embed) + 32(spatial_proj) = 832`
  - Head B/C 입력: `768 + 64(feature_embed) + 32(spatial_proj) = 864`
  - spatial_feat(24-dim) 유지

### 학습 스크립트
- **`src/phase17_train.py`**: phase16_train.py 기반 최소 변경
  - `VideoHierarchicalDatasetV17`: 단일 `frames (16, 3, 224, 224)` 반환
  - slow/fast 이중 입력 → 단일 frames 입력
  - lr_head: 1e-3 → 5e-4, lr_backbone: 1e-5 → 5e-6 (ViT 안정화)
  - freeze_epochs: 3 → 5 (ViT는 더 큰 모델)

### warm-start 전략
- Phase 14 `best_mae.pt`에서 헤드 가중치 부분 재사용
  - `group_embed`, `feature_embed`, `spatial_proj`: 차원 동일 → 그대로 로드
  - `head_a/b/c` 두 번째 이후 Linear: 차원 동일 → 로드
  - `head_a/b/c` 첫 번째 Linear: 입력 차원 불일치 → 랜덤 초기화 유지
  - `slow_pathway.*`, `fast_pathway.*`: 이름 불일치 → 자동 무시
- backbone(VideoMAE): pretrained 가중치 사용
- optimizer/scheduler: cold start (이종 전환)

### 사용 Slurm 스크립트
- `scripts/phase17_train_slurm.sh`

### CONFIG 주요 변경 (Phase 16 대비)

| 항목 | Phase 16 | Phase 17 |
|------|----------|----------|
| 백본 | SlowFast (ResNet-50 기반) | VideoMAE ViT-B |
| visual_dim | 2304 | 768 |
| 입력 | slow(8f, 224) + fast(32f, 96) | frames(16f, 224) |
| lr_head | 1e-3 | **5e-4** |
| lr_backbone | 1e-5 | **5e-6** |
| freeze_epochs | 3 | **5** |

## 3. 실험 결과 및 성능 (Results)

### Job 제출 기록

| Job ID | 구분 | 제출일 | 결과 | 비고 |
|--------|------|--------|------|------|
| (미제출) | phase17 warm-start | 2026-10-03 | 대기 | Phase14 best_mae.pt 헤드 재사용 |

### 주요 지표 (Metrics)

(실험 결과 대기 중)

- 기준선:
  - Phase 14 best: MAE=19.82, a_acc=0.5485 ← **돌파 목표**
  - Phase 16 best: MAE=20.98, a_acc=0.5299
  - Random baseline: MAE≈27

### 초기 수렴 판단 기준 (Ep 1~10)

| 지표 | 정상 수렴 기준 | 비고 |
|------|--------------|------|
| MAE Ep10 | < 22 | Phase 16 초반 23~25 대비 |
| feat_acc Ep10 | > 0.60 | VideoMAE 표현력 기여 확인 |
| loss | 안정적 감소 | Phase 16 진동 0.03~0.38 해소 여부 |

## 4. 결론 및 향후 계획 (Next Step)

- **가설 검증 결과**: (대기 중)
- **성공 시 다음 작업**: VideoMAE-large 또는 VLM text embedding fusion 추가
- **실패 시 다음 작업**: Video Swin Transformer 시도, 또는 데이터 augmentation 강화
