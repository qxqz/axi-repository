# Phase 30: Ego Motion 보정 궤적

## 문제
Phase 29에서 1POV의 ego motion이 bbox 궤적을 오염시킴을 확인. 카메라 움직임 제거 필요.

## 해결
ORB keypoint → RANSAC homography로 ego motion 추정 → bbox 좌표를 첫 프레임 기준으로 보정 → TrajectoryEncoder에 입력. MAE=20.86(Ep51)으로 Phase 25(19.84)보다 오히려 악화 — homography 추정 품질이 블랙박스 환경에서 불안정.

## 관련 파일
- `src/models/ego_motion.py`
- `src/phase30_preprocess.py`
- `src/phase30_train.py`
