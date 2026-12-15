# Phase 16: Spatial Context Feature Fusion

## 문제
Phase 15 실패 후 feat_acc 0.69 병목의 원인을 공간 정보 부재로 추정.

## 해결
GT bbox에서 24차원 공간 관계 feature(A/B 위치, IoU, L2 거리 등) 추출 → 32차원 projection 후 head에 concat. MAE=20.98(Ep46), feat_acc 0.70으로 미미한 개선. Loss 진동(0.03~0.38)이 심해 학습 불안정.

## 관련 파일
- `src/data/spatial_features.py`
- `src/models/slowfast_classifier.py`
- `src/legacy/phase16_train.py`
