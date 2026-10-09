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
| 146394 | phase21 eval | 2026-10-09 | 완료 | ObjectTracker ON + OFF 비교 |

### 주요 지표 (Metrics)

| 지표 | ObjectTracker OFF (baseline) | ObjectTracker ON |
|------|------|------|
| MAE (A/B) | **31.98** | 32.61 (악화) |
| Within 10 | 34.6% | 34.3% |
| Within 20 | 50.3% | 50.4% |
| Type Exact Match | 6.4% | **9.3%** (개선) |
| Mean Confidence | 0.41 | 0.34 |

### Fact 분포 (ObjectTracker ON)
- `opponent_motion`: u_turn 297건 과다 (bbox 궤적으로 u_turn/회전 구분 어려움)
- `ego_motion`: straight 901→755, u_turn 169건 신규 발생 (CV 기반보다 부정확)
- `opponent_direction`: left 374, right 330, front 130
- `collision_point`: front 4, side 2 (대부분 미탐지)

### 로그/체크포인트 위치
- Slurm Log: `logs/146394-phase21-eval.out`
- 결과: `outputs/phase21/`, `outputs/phase21_baseline/`

## 4. 결론 및 향후 계획 (Next Step)

- **가설 검증 결과**: 실패 — ObjectTracker가 MAE를 0.63 악화시킴
- **시사점**:
  - Type Exact Match 6.4%→9.3% 개선은 규칙 매칭 자체는 더 다양해졌다는 의미
  - 그러나 opponent_motion의 u_turn 오분류(297건)가 틀린 규칙을 활성화시켜 MAE 악화
  - GT bbox 궤적만으로는 motion 6분류 정확도가 부족
- **다음 작업**:
  - 규칙 테이블 가중치/threshold 조정
  - 또는 end-to-end(Phase 14, MAE=19.82) 접근 재강화
