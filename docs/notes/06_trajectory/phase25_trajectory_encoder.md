# Phase 25: Trajectory Temporal Encoder

## 문제
Phase 14~24의 시각 feature만으로는 MAE 19.82 돌파 불가. 시간에 따른 차량 궤적 동태가 추가 정보를 줄 수 있음.

## 해결
GT bbox 시계열(T=16, 17채널: A/B 위치 + 파생 feature) → 1D-CNN 인코더(17→32→64→64) → 64차원 벡터를 헤드에 concat. MAE=19.84(Ep55)로 baseline과 동일 — ego motion이 bbox 좌표를 오염시켜 궤적 정보가 무효화됨.

## 관련 파일
- `src/models/trajectory_encoder.py`
- `src/phase25_train.py`
