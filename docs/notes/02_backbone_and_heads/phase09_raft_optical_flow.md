# Phase 9: Motion-Aware SlowFast (RAFT Optical Flow)

## 문제
SlowFast의 Fast 경로만으로는 역주행, 추월 등의 모션 패턴을 구분하지 못함 (feat_acc=0%).

## 해결
RAFT optical flow를 별도 추출하고, ego-motion compensation 후 잔차 flow를 128차원 인코더로 융합. MAE=33.63으로 실패 — flow 품질이 블랙박스 영상(야간, 흔들림)에서 불안정.

## 관련 파일
- `src/preprocess/extract_flow.py`
- `src/models/motion_aware_slowfast.py`
- `src/phase9_train.py`
