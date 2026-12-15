# Phase 4: CV Feature Scoring

## 문제
사고유형 판별에 필요한 세부 행동(신호위반, 중앙선침범 등)을 CV 기반으로 점수화할 방법 필요.

## 해결
YOLOv8 객체 검출 + 궤적 분석으로 각 feature에 대한 confidence score를 산출. 전체 MAE=31.06으로, A/B 시점 혼재 문제가 발견되어 Phase 5로 전환.

## 관련 파일
- `src/models/feature_scorer.py`
- `src/models/priority_detector.py`
