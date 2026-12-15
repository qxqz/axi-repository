# Phase 11: GT-Conditioned A/B Head (HITL 최적화)

## 문제
Soft embedding(feat_probs@embed)이 여전히 노이즈가 커서 a/b_acc가 20%에서 정체.

## 해결
Hard index conditioning (p=0.8 GT, p=0.2 Top-K 샘플)으로 teacher forcing 비율 조정. MAE=20.73, a_acc=0.5453으로 개선. Phase 10-3 체크포인트에서 warm-start.

## 관련 파일
- `src/legacy/phase11_train.py`
- `scripts/phase11_warmstart_slurm.sh`
