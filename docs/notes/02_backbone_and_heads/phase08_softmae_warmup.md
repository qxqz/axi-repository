# Phase 8: Soft MAE Loss + Backbone Warmup

## 문제
Phase 7에서 분류 loss와 회귀(과실비율) 목표 간 불일치. a/b_acc가 0.55에서 정체.

## 해결
미분 가능한 Soft MAE loss(expected negligence 기반) 도입 + backbone LR warmup 스케줄 적용. MAE=32.18로 개선 실패. 다만 공간/시간 오류 분포 분석을 통해 Layer 1(feature 분류)이 병목임을 진단.

## 관련 파일
- `src/phase8_train.py`
- `src/phase8_eval_breakdown.py`
