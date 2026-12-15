# Phase 14: Oracle GT-Conditioned (p=1.0) 상한선 측정

## 문제
a/b_acc 0.55 ceiling이 teacher forcing 비율(p=0.8) 때문인지, 구조적 한계인지 판별 필요.

## 해결
GT hard index를 100% 사용하는 oracle 조건으로 실험. MAE=19.82(Ep37 best), a_acc=0.5485. 100% GT에서도 ceiling이 존재 → 구조적 병목 확인. 이후 모든 실험의 baseline이 됨.

## 관련 파일
- `src/legacy/phase12_train.py` (재활용)
- `scripts/phase12_train_car_slurm.sh`
