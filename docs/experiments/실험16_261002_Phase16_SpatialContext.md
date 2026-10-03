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
| 145208 | phase16 warm-start | 2026-10-02 | 완료 | Phase14 best_mae.pt (Ep37) 기반 |

### 주요 에폭별 지표

| Epoch | MAE | feat_acc | a_acc | b_acc | a_rank_mae | head_lr | 비고 |
|-------|-----|----------|-------|-------|-----------|---------|------|
| 38 | 24.69 | 0.6418 | 0.4648 | 0.4531 | 0.946 | 1e-3 | warm-start 초반 불안정 |
| 39 | 23.81 | 0.6413 | 0.4803 | 0.4547 | 0.949 | 1e-3 | |
| 40 | 21.43 | 0.6930 | 0.5352 | 0.5005 | 0.705 | 1e-3 | 첫 기준선 근접 |
| 41 | 23.42 | 0.6439 | 0.4590 | 0.4627 | 0.938 | 1e-3 | 재진동 |
| 42 | 21.48 | 0.6887 | 0.5192 | 0.5027 | 0.833 | 1e-3 | |
| 44 | 21.58 | 0.7010 | 0.5165 | 0.4968 | 0.889 | 1e-3 | feat_acc 0.70 돌파 |
| **46** | **20.98** | 0.6919 | 0.5299 | 0.5075 | 0.728 | 5e-4 | **best_mae, LR 감소 직후** |
| 49 | 21.87 | 0.6786 | 0.5245 | 0.5053 | 0.795 | 5e-4 | |
| 52 | 21.34 | 0.6972 | 0.5208 | 0.5112 | 0.825 | 5e-4 | |
| 53 | 21.04 | 0.6706 | 0.5155 | 0.5144 | 0.754 | 5e-4 | |
| 57 | 21.21 | 0.6855 | 0.5357 | 0.5139 | 0.741 | 2.5e-4 | a_acc 최고 (0.5357) |
| 58 | 21.06 | 0.6983 | 0.5362 | 0.5197 | 0.768 | 2.5e-4 | a_acc+b_acc 동시 최고 |
| 60 | 21.24 | 0.6935 | 0.5341 | 0.5123 | 0.809 | 2.5e-4 | 최종 |

### 최종 요약

| 구분 | MAE | a_acc | b_acc | feat_acc | a_rank_mae |
|------|-----|-------|-------|----------|-----------|
| Phase 14 best (기준선) | **19.82** | 0.5485 | — | — | — |
| Phase 16 best_mae (Ep46) | 20.98 | 0.5299 | 0.5075 | 0.6919 | 0.728 |
| Phase 16 best_a_acc (Ep58) | 21.06 | **0.5362** | **0.5197** | 0.6983 | 0.768 |

- **로그 경로**: `logs/145208-phase16-car.out`
- **체크포인트**: `outputs/checkpoints/phase16_car/best_mae.pt` (Ep46, MAE=20.98)

### 관찰 사항

1. **Phase14 best(19.82) 미경신**: Ep46에서 20.98로 근접했으나 돌파 실패.
2. **학습 불안정 (loss 진동)**: loss가 에폭마다 0.03~0.38로 크게 진동. spatial_proj warm-start 초기 충돌로 추정.
3. **feat_acc 개선**: 0.69~0.70 수준으로 Phase 14 대비 소폭 향상. spatial feature가 사고유형 분류에는 기여.
4. **a_acc ceiling 유지**: 0.53~0.54 수준 → Phase 14(0.5485)와 사실상 동일. spatial feature가 a_progress 분류에는 큰 기여 없음.
5. **oracle gap 여전히 큼**: oracle a_acc ≈ 0.71~0.73 vs 실제 0.53 → 0.18~0.20 gap 유지.

## 4. 결론 및 향후 계획 (Next Step)

- **가설 검증 결과**: **부분 성공 / 핵심 가설 미검증**
  - spatial feature는 feat_acc(사고유형)에 소폭 기여하나, a_acc(진행단계)와 MAE 개선에는 실질적 기여 없음.
  - 근본적 ceiling(a_acc≈0.54, MAE≈20)은 여전히 돌파 불가.

- **시사점**:
  - loss 진동이 심한 것으로 보아 warm-start + spatial_proj random init 간 학습 불균형 발생.
  - spatial feature 자체가 아닌 **학습 안정성 문제**가 주요 원인일 수 있음.
  - feat_acc는 이미 0.69~0.70으로 수렴 중 → 사고유형 분류는 포화 상태.

- **다음 작업 후보**:
  1. **Phase 17-A**: spatial_proj만 먼저 freeze 해제 후 학습 (2-stage fine-tuning) → warm-start 불균형 해소
  2. **Phase 17-B**: backbone 교체 (VideoMAE / Video Swin Transformer)
  3. **Phase 17-C**: a_progress 전용 regression head 추가 (CE + MSE 혼합)
