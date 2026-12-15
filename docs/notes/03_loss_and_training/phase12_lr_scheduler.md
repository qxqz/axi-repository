# Phase 12: LR Scheduler + Soft MAE 즉시 활성화

## 문제
Phase 11 warm-start에서 LR이 고정되어 학습이 21.34→21.14 수준에서 진동.

## 해결
ReduceLROnPlateau 스케줄러 + Soft MAE를 epoch 1부터 활성화. MAE=20.96으로 미세 개선. Cold-start는 MAE 28.53으로 실패 → warm-start 필수 확인.

## 관련 파일
- `src/legacy/phase12_train.py`
- `scripts/phase12_train_car_slurm.sh`
