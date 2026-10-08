# [실험21] 261009 - Phase 21: GT Bbox Object Tracking 기반 Fact 추출

## 1. 개요 및 목적 (Why)

- **시도 배경**: Phase 18 Step 1(MAE=31.98)에서 opponent 정보가 전혀 없어 규칙 엔진의 opponent 관련 규칙(10개)이 활성화되지 않았음. 이미지 라벨에 isObjectA/B bbox가 프레임 단위로 존재하므로, GT bbox로 opponent trajectory를 추출하면 규칙 매칭 정확도를 크게 개선 가능.
- **가설**: GT bbox 기반 opponent_direction + opponent_motion + ego_motion 6분류 추가 시, Phase 18 대비 MAE 대폭 개선.
- **기준선**: Phase 18 Step 1 MAE=31.98 (opponent 정보 없음), Phase 14 MAE=19.82 (end-to-end)

## 2. 주요 변경 사항 (What)

### 신규 모듈
- **`src/models/object_tracker.py`**: GT bbox 기반 궤적 분석
  - isObjectB bbox → opponent_direction (left/right/front)
  - isObjectB bbox 궤적 → opponent_motion (straight/left_turn/right_turn/lane_change/u_turn)
  - isObjectA bbox 궤적 → ego_motion_refined (6분류)
  - B bbox 면적 변화율 → relative_speed_change
  - A/B 최종 위치 → collision_point (front/side/rear)

### 수정 모듈
- **`src/models/fact_extractor.py`**: ObjectTracker 통합, extract()에 image_labels 파라미터 추가

### 신규 스크립트
- `src/phase21_eval.py`: image_labels 전달 + Phase 18 baseline 비교
- `scripts/phase21_eval_slurm.sh`: ObjectTracker ON/OFF 동시 실행

### 사용 Slurm 스크립트
- `scripts/phase21_eval_slurm.sh`

## 3. 실험 결과 및 성능 (Results)

### Job 제출 기록

| Job ID | 구분 | 제출일 | 결과 | 비고 |
|--------|------|--------|------|------|
| (대기) | phase21 eval | 2026-10-09 | | ObjectTracker ON + OFF 비교 |

### 주요 지표 (Metrics)
(Job 완료 후 기록)

## 4. 결론 및 향후 계획 (Next Step)

- (결과 대기)
- **성공 시**: YOLO detection 기반 tracking으로 교체 → 라벨 없이도 동작
- **실패 시**: 규칙 테이블 가중치 조정 / 규칙 추가
