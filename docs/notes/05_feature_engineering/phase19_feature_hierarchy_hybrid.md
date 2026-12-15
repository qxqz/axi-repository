# Phase 19: Feature Head + Hierarchy Lookup 하이브리드

## 문제
Phase 18에서 규칙 엔진 실패. Phase 14의 feature head(top-1 예측)를 활용해 hierarchy에서 직접 과실비율을 조회하는 방식 시도.

## 해결
Feature top-1 예측 → 해당 feature의 평균 과실비율로 매핑. MAE=30.16으로 실패 — 같은 feature 내에서도 과실비율 분포가 60~100으로 넓어서 평균 전략이 무의미.

## 관련 파일
- `src/phase19_eval.py`
