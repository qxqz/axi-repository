# Phase 10: FocalLoss + Curriculum Soft MAE + Top-K HITL

## 문제
희소 feature 클래스의 학습 불균형. feat_top3_recall과 neg_coverage 목표 미달.

## 해결
FocalLoss(gamma=2, 빈도 기반 alpha) + curriculum soft MAE(feat_acc≥0.4일 때 활성화) + feature oversampling. MAE=23.70, feat_top3_recall=90.4%, neg_cov10=86.0%으로 첫 목표 달성.

## 관련 파일
- `src/legacy/phase10_train.py`
- `scripts/phase10_train_car_slurm.sh`
