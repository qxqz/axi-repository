# [실험16] 261002 - Phase 16: Spatial Context Feature Fusion

## 1. 개요 및 목적 (Why)

- **시도 배경**: Phase 10~15 동안 loss 함수(FocalLoss, OrdinalLoss), LR 스케줄링, warm-start 등 학습 최적화만 반복. MAE 19~21에서 돌파 불가. Phase 15 OrdinalLoss cold start는 오히려 퇴보(Ep20 MAE=32).
- **근본 원인 진단**: 모델 입력이 raw 비디오 프레임 + group_id 정수 1개뿐. 59×159×147 조합 분류에 정보량이 부족.
- **가설**: AIHUB 이미지 라벨의 bbox(objectA/B 위치, 크기, 관계)를 spatial feature로 가공해 모델에 주입하면, 사고 유형 판별에 직접적 단서가 되어 feature_acc → a_acc → MAE 모두 개선 가능.

## 2. 주요 변경 사항 (What)

### 신규 모듈
- **`src/data/spatial_features.py`**: 이미지 라벨 bbox에서 프레임별 12-dim spatial feature 추출
  - A/B bbox 중심 위치 (정규화), 상대 위치 (dx, dy)
  - 면적 비율, IoU, 중심간 L2 거리, 화면 중앙 근접도
  - 시퀀스 요약: temporal_mean(12) + temporal_gradient(12) = **24-dim**

### 모델 수정
- **`src/models/slowfast_classifier.py`**: `spatial_feat_dim` 파라미터 추가
  - `spatial_proj`: MLP (24 → 64 → 32)
  - Head A 입력: visual(2304) + group_embed(32) + spatial_proj(32) = 2368-dim
  - Head B/C 입력: visual(2304) + feature_embed(64) + spatial_proj(32) = 2400-dim
  - `spatial_feat=None`이면 기존 동작 유지 (backward compatible)

### 데이터셋
- **`src/phase16_train.py`**: `VideoHierarchicalDatasetV16` (V10 상속)
  - `__getitem__`에서 image_labels의 bbox를 파싱해 spatial feature 반환
  - 반환 9-tuple: 기존 8-tuple + (spatial_feat,)

### 학습 설정
- Phase 14 best_mae.pt (Ep37, MAE=19.82)에서 warm-start
- spatial_proj만 random init, 나머지 기존 가중치 유지
- OrdinalLoss 비활성화 (w_ord=0.0) — Phase 15 결과 퇴보 확인
- 나머지 설정: Phase 14/15와 동일

### 사용 Slurm 스크립트
- `scripts/phase16_train_slurm.sh`

## 3. 실험 결과 및 성능 (Results)

### Job 제출 기록

| Job ID | 구분 | 제출일 | 결과 | 비고 |
|--------|------|--------|------|------|
| (미제출) | phase16 warm-start | 2026-10-02 | 대기 | Phase14 best_mae.pt 기반 |

### 주요 지표 (Metrics)

(실험 결과 대기 중)

- 기준선:
  - Phase 14 best: MAE=19.82, a_acc=0.5485
  - Phase 15c cold start Ep20: MAE=32.54, a_acc=0.274
  - Random baseline: MAE≈27

## 4. 결론 및 향후 계획 (Next Step)

- **가설 검증 결과**: (대기 중)
- **성공 시 다음 작업**: VLM text embedding fusion (방향 B) 추가
- **실패 시 다음 작업**: spatial feature 차원/구성 변경, 또는 YOLO 기반 실시간 bbox 추출 검토
