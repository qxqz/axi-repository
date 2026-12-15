# Phase 20: 14-class 과실비율 직접 분류

## 문제
Phase 19의 평균 전략 실패. 과실비율(neg_a)이 0,10,20,...,100의 14개 이산값이므로 직접 분류 가능.

## 해결
Phase 14 backbone 고정, head_neg(14-class) only 학습. 초기 MAE=7.33 보고되었으나 데이터 split artifact로 인한 것. 공정한 split 적용 시 MAE=18.95.

## 관련 파일
- `src/models/slowfast_classifier.py`
- `src/phase20_train.py`
