# Phase 31: VideoMAE 백본 Fine-tuning 재시도

## 문제
Phase 17에서 VideoMAE가 MAE=23.09로 실패했지만, LR 스케줄링 없이 순수 pretrain만 사용한 것이 원인일 수 있음.

## 해결
VideoMAE-B + LR scheduler + soft_mae curriculum 적용. Phase 14 헤드 warm-start 후 fine-tune. Best MAE=20.40(3회 시도). soft_mae 활성화 시 불안정, resume 시 epoch 리셋 버그로 반복 중단. Phase 14(19.82) 미달.

## 관련 파일
- `src/legacy/phase17_train.py` (재활용)
- `scripts/phase31_train_slurm.sh`
