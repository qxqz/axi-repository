# [실험30] 261105 - Phase 30 Ego Motion 보정 Trajectory

## 1. 개요 및 목적 (Why)
- **시도 배경**: Phase 29에서 3인칭(카메라 고정)에서 trajectory 효과 −1.24 확인. 1인칭에서는 효과 없음 (ego motion 혼재)
- **가설**: ORB 특징점 기반 homography로 ego motion 보정 → bbox를 첫 프레임 좌표계로 변환 → 순수 상대차 움직임만 캡쳐 → MAE 개선
- **방법**:
  1. 연속 프레임 쌍에서 ORB 특징점 매칭 → homography 추정
  2. 누적 homography로 모든 프레임 bbox를 첫 프레임 좌표계로 변환
  3. 보정된 좌표로 (T=16, 17ch) trajectory 시계열 생성
  4. Phase 14 warm-start + TrajectoryEncoder 학습

## 2. 주요 변경 사항 (What)
- **`src/models/ego_motion.py`** (신규):
  - `estimate_homography()`: ORB + BFMatcher + RANSAC homography
  - `compensate_bbox_point()`: 누적 homography로 좌표 변환
  - `extract_ego_compensated_trajectory()`: 영상 로드 → homography 추정 → 보정된 trajectory 추출
- **`src/phase30_preprocess.py`** (신규): 전체 데이터셋 ego trajectory 사전 추출 → .npy 캐시
- **`src/phase30_train.py`** (신규): Phase 25 기반, 캐시 로드 방식으로 학습
- **`scripts/phase30_preprocess.sh`**: Training + Validation 전처리
- **`scripts/phase30_train_slurm.sh`**: 학습 실행

## 3. Job 기록

### Job ??? — 전처리 (2026-11-05)
- **스크립트**: `scripts/phase30_preprocess.sh`
- **노드**: moana-u3
- **작업**: Training + Validation ego trajectory 추출 (stride=3)
- **로그**: `logs/???-phase30-preprocess.out`
- **상태**: 대기

### Job ??? — 학습 (2026-11-05)
- **스크립트**: `scripts/phase30_train_slurm.sh`
- **노드**: moana-u3
- **작업**: Phase 14 warm-start + ego-compensated trajectory encoder 학습 (60 epoch)
- **로그**: `logs/???-phase30-train.out`
- **상태**: 전처리 완료 후 제출

## 4. 실험 결과 및 성능 (Results)

| 모델 | MAE | 비고 |
|------|-----|------|
| Phase 14 (baseline) | 19.82 | SlowFast only |
| Phase 25 (raw traj) | 19.84 | raw bbox trajectory — 효과 없음 |
| **Phase 30** | — | ego-compensated trajectory |

## 5. 결론 및 향후 계획 (Next Step)
- Phase 30 MAE < 19.82 → ego motion 보정 유효 → Phase 32 (backbone + ego motion)로 확장
- Phase 30 MAE ≥ 19.82 → trajectory 자체 한계 → Phase 31 backbone 교체로 직행
