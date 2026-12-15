# Phase 22: SlowFast + GT Bbox Feature 하이브리드

## 문제
Phase 21의 categorical feature 실패. 연속값 bbox 통계가 더 유용할 수 있음.

## 해결
GT bbox 궤적에서 20차원 연속 통계(위치, 속도, 가속도 등) 추출 → 32차원 projection 후 SlowFast에 concat. MAE=20.21로 baseline(19.82) 대비 악화 — backbone이 이미 학습한 정보와 중복.

## 관련 파일
- `src/models/bbox_features.py`
- `src/phase22_train.py`
