# Phase 15: Ordinal Loss + Regression Head

## 문제
CE loss가 a/b_progress의 순서(ordinal) 구조를 무시. 인접 클래스 오분류의 페널티가 동일.

## 해결
Gaussian soft-target 기반 OrdinalLoss + 회귀 head 추가. Warm-start 시 MAE=21.81로 오히려 붕괴. Cold-start도 MAE 32 수준. Ordinal 구조가 아니라 feature 분류 자체가 병목.

## 관련 파일
- `src/models/ordinal_loss.py`
- `src/legacy/phase15_train.py`
