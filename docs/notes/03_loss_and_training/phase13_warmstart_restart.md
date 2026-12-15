# Phase 13: Phase 10-3 Warm-start 재시작

## 문제
Phase 11/12의 체크포인트가 오염되어 추가 학습 효과 없음. 가장 깨끗한 Phase 10-3(feat_acc=0.662)로 복귀 필요.

## 해결
Phase 10-3 체크포인트에서 재시작, Soft MAE 즉시 활성화 + LR decay. MAE=20.68(Ep55 best). 여전히 a_acc 0.55 ceiling 돌파 불가.

## 관련 파일
- `src/legacy/phase12_train.py` (재활용)
- `scripts/phase12_train_car_slurm.sh`
