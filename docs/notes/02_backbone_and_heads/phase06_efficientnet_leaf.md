# Phase 6: EfficientNet-B2 Leaf 분류 모델

## 문제
CV 휴리스틱(Phase 1~5)으로는 한계가 명확. 434개 leaf type을 직접 분류하는 딥러닝 모델이 필요.

## 해결
EfficientNet-B2 (ImageNet pretrained) + temporal pooling + group-conditioned head (25개 object×place 그룹)로 계층적 분류기 구현. 디버그 MAE=21.43이었으나 풀 학습 시 MAE=34.82로 과적합 실패.

## 관련 파일
- `src/models/leaf_classifier.py`
- `src/phase6_train_classifier.py`
- `scripts/phase6_train_slurm_debug.sh`
