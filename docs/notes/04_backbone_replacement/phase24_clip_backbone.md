# Phase 24: CLIP ViT-B/16 백본 교체

## 문제
Phase 14 feat_acc=0.69 정체. 시각적으로 유사하지만 법적으로 다른 사고유형(추돌 vs 역주행 등)을 구분하려면 의미론적 표현이 필요.

## 해결
openai/clip-vit-base-patch16 (4억 이미지-텍스트 쌍 학습)으로 교체. 프레임별 CLIP 인코딩 → temporal mean pooling → 768차원. torch 2.5 보안 에러로 실험 완주에 어려움 발생.

## 관련 파일
- `src/models/clip_classifier.py`
- `src/phase24_train.py`
