# Phase 17: VideoMAE ViT-B 백본 교체

## 문제
SlowFast(ResNet-50, ImageNet pretrain)의 시공간 표현력이 MAE 19.82에서 한계. Transformer 기반 백본 시도 필요.

## 해결
MCG-NJU/videomae-base (ViT-B, Kinetics-400 self-supervised pretrain, 768차원)로 교체. 동일 헤드 구조 유지. MAE=23.09로 오히려 악화 — ViT가 이 태스크에서 ResNet-50보다 나은 표현을 제공하지 못함.

## 관련 파일
- `src/models/videomae_classifier.py`
- `src/legacy/phase17_train.py`
