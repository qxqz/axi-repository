# Phase 7: SlowFast + 계층적 헤드 분류기

## 문제
Phase 6의 단일 스트림 EfficientNet이 움직임 정보를 포착하지 못해 과적합. 외관과 모션을 동시에 학습하는 구조 필요.

## 해결
SlowFast(ResNet-50 기반) 이중 스트림 백본 + 3단계 계층적 헤드(feature→a_progress→b_progress)로 구조 변경. Teacher forcing 적용. MAE=31.76으로 오히려 악화 — loss는 감소하지만 MAE는 증가하는 불일치 발견.

## 관련 파일
- `src/models/slowfast_classifier.py`
- `src/phase7_train_hierarchical.py`
