# [실험22] 261009 - Phase 22: SlowFast + GT Bbox Feature 하이브리드

## 1. 개요 및 목적 (Why)

- **시도 배경**: Phase 21에서 GT bbox → 카테고리 분류(u_turn 등) → 규칙 엔진 방식이 MAE=32.61로 실패. 카테고리 분류 로직(sign_changes 기반)이 bbox 노이즈에 취약하여 오분류 발생. 규칙 기반으로는 모든 모션 조합을 커버할 수 없음.
- **가설**: GT bbox 궤적의 raw 통계값(20-dim)을 신경망에 직접 전달하면, 모델이 모션 패턴을 스스로 학습하여 Phase 14(MAE=19.82) 대비 개선 가능.
- **기준선**: Phase 14 MAE=19.82 (end-to-end SlowFast, bbox 정보 없음)

## 2. 주요 변경 사항 (What)

### 신규 모듈
- **`src/models/bbox_features.py`**: GT bbox → 20-dim continuous feature 추출
  - B(opponent) 궤적 10d: init/final 위치, 이동량, 면적변화, 수평비율, 방향전환빈도, 프레임수
  - A(ego) 궤적 10d: 동일 구조

### 수정 모듈
- **`src/models/slowfast_classifier.py`**: `bbox_feat_dim` 파라미터 추가
  - bbox_proj: Linear(20→64→32) projection
  - Head A/B/C 입력에 bbox_proj 출력 concat
- **`src/phase22_train.py`**: Phase 14 기반 학습 스크립트
  - `VideoBboxDataset`: bbox feature 사전 추출 + 배치 포함
  - Phase 14 best checkpoint에서 warm-start (strict=False)
  - bbox_proj에 lr_head × 3 적용 (새 파라미터 빠른 수렴)

### 사용 Slurm 스크립트
- `scripts/phase22_train_slurm.sh`

## 3. 실험 결과 및 성능 (Results)

### Job 제출 기록

| Job ID | 구분 | 제출일 | 결과 | 비고 |
|--------|------|--------|------|------|
| 146411 | phase22 train | 2026-10-09 | 실패 | shape mismatch (head_a 2336→2368) |
| 146413 | phase22 train | 2026-10-09 | (실행 중) | 부분 복사로 수정 후 재제출 |

### 주요 지표 (Metrics)

| 지표 | Phase 22 | Phase 14 (기준) |
|------|----------|-----------------|
| **MAE** | **20.21** | **19.82** |
| Feature 정확도 | 0.687 | ~0.69 |
| A 정확도 | 0.537 (oracle 0.736) | 0.521 (oracle 0.714) |
| B 정확도 | 0.513 (oracle 0.691) | 0.508 (oracle 0.690) |
| Feature Top-3 | 0.893 | ~0.88 |
| ±10 이내 | 0.641 | ~0.64 |
| ±20 이내 | 0.710 | ~0.71 |

- Early stopping: epoch 15 best → epoch 30 종료 (patience=15)
- 학습 시간: 22h 36m (moana-u3, GPU 1장)
- 로그: `logs/146413-phase22-bbox.out`
- 체크포인트: `outputs/checkpoints/phase22_car/`
- 평가 결과: `outputs/phase22_car_eval.json`

## 4. 결론 및 향후 계획 (Next Step)

- **가설 검증 결과**: 실패 — MAE 20.21로 Phase 14(19.82) 대비 0.39 악화
- **시사점**:
  - GT bbox 20-dim 통계 feature를 concat하는 방식은 SlowFast backbone이 이미 학습한 정보와 중복되거나, 오히려 noise로 작용
  - A/B 정확도가 미세 개선(+1.6%/+0.5%)됐지만 MAE 개선으로 이어지지 않음
  - bbox feature가 유효하려면 더 풍부한 temporal encoding(LSTM 등)이 필요할 수 있으나, 투자 대비 효과 불확실
