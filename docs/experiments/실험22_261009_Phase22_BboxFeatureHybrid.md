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
| (대기) | phase22 train | 2026-10-09 | | Phase14 warm-start + bbox feat |

### 주요 지표 (Metrics)
(Job 완료 후 기록)

## 4. 결론 및 향후 계획 (Next Step)

- (결과 대기)
- **성공 시 (MAE < 19)**: bbox feature → YOLO detection 기반으로 교체 (GT 의존 제거)
- **실패 시**: bbox feature 차원 확장 (옵션 B: LSTM 인코딩) 또는 feature 선택 분석
