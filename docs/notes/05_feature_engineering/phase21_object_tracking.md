# Phase 21: GT Bbox 기반 Object Tracking

## 문제
Phase 18에서 상대 차량 정보 부재가 실패 원인. GT bbox 궤적으로 상대 차량 행동을 추출 시도.

## 해결
GT bbox → opponent_direction/motion + ego_motion 6-class 추출. MAE=32.61(+0.63 악화) — u-turn 오분류, categorical feature가 너무 조잡.

## 관련 파일
- `src/models/object_tracker.py`
- `src/phase21_eval.py`
