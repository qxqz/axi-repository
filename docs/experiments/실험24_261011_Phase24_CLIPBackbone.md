# [실험24] 261011 - Phase 24: CLIP ViT-B/16 Backbone 교체

## 1. 개요 및 목적 (Why)

- **시도 배경**: Phase 14 MAE=19.82 이후 10개 Phase(15~23) 연속 미경신. ResNet-50 ImageNet pretrain의 의미론적 표현력 한계가 feat_acc=0.69 정체 원인으로 추정.
- **가설**: CLIP ViT-B/16은 4억 이미지-텍스트 쌍으로 의미론적 정렬 학습 → "추돌" vs "역주행" 등 시각적으로 유사하지만 법적으로 다른 사고유형 구분에 유리 → feat_acc↑ → MAE↓
- **기준선**: Phase 14 MAE=19.82 (feat_acc=0.69, feat_top3=0.88)
- **VideoMAE(Phase 17) 대비**: self-supervised 재구성이 아닌 텍스트-이미지 정렬 학습 → 의미적 분류에 유리

## 2. 주요 변경 사항 (What)

### 신규 파일
- **`src/models/clip_classifier.py`**: CLIP ViT-B/16 backbone + 계층적 헤드
  - 입력: (B, T=8, 3, 224, 224) → 프레임별 CLIP 인코딩 → temporal mean pooling → (B, 768)
  - Head A/B/C: VideoMAE classifier와 동일 구조 (768-dim 기반)
  - spatial_feat 제거 (Phase 16에서 효과 미미)
- **`src/phase24_train.py`**: CLIP 기반 학습 스크립트
  - slow_frames만 사용 (fast_frames 불필요)
  - freeze_epochs=5 → backbone 동결 후 head 선학습
  - lr_backbone=1e-6 (CLIP은 매우 낮은 lr)
  - Phase 14 warm-start (head weights 부분 복사)

### 사용 Slurm 스크립트
- `scripts/phase24_train_slurm.sh`

## 3. 실험 결과 및 성능 (Results)

### Job 제출 기록

| Job ID | 구분 | 제출일 | 결과 | 비고 |
|--------|------|--------|------|------|
| 147007 | phase24 train | 2026-10-11 | 실패 | torch.load 보안 에러 (torch 2.5 < 2.6) |
| 147019 | phase24 train | 2026-10-11 | 실패 | 환경변수 무시됨, 동일 에러 |
| 147021 | phase24 train | 2026-10-11 | 실패 | monkey-patch 위치가 늦어 동일 에러 |
| 147023 | phase24 train | 2026-10-11 | (실행중) | 패치를 학습 스크립트 최상단으로 이동 |

### 주요 지표 (Metrics)
(Job 완료 후 기록)

## 4. 결론 및 향후 계획 (Next Step)

- (결과 대기)
- **성공 시 (MAE < 18, feat_acc > 0.73)**: CLIP backbone 확정, 추가 최적화
- **부분 성공 (MAE < 19, feat_acc > 0.71)**: SigLIP 또는 temporal attention 추가 시도
- **실패 시 (feat_acc ≤ 0.69)**: 순수 시각 모델의 한계 → HITL top-3에 집중
