# Phase 23: Feature Group 축소 (59→35)

## 문제
59-way feature 분류가 너무 어려움 (feat_acc=0.69 ceiling). 유사 과실패턴끼리 묶으면 분류 난이도 감소 기대.

## 해결
과실비율 패턴이 유사한 feature를 35개 그룹으로 병합. MAE=23.34로 오히려 악화 — 그룹 정확도도 0.70으로 개선 없고, conditioning 정보 손실.

## 관련 파일
- `configs/feature_groups.json`
- `src/phase23_train.py`
