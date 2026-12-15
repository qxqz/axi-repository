# Phase 32: Frozen Backbone 비교 (VideoMAE-Large, X-CLIP)

## 문제
Fine-tuning이 gradient 충돌을 유발할 가능성. 대형 frozen backbone + head-only 학습이 더 안정적일 수 있음.

## 해결
두 가지 frozen backbone 비교:
- **Phase 32a** (VideoMAE-Large, 1024차원): OOM 실패 (A2000 12GB 부족)
- **Phase 32b** (X-CLIP-Base, 768차원): MAE=23.15로 Phase 14(19.82) 미달. 시간 초과로 중단.

## 관련 파일
- `src/models/flexible_backbone_classifier.py`
- `scripts/phase32a_videomae_large_slurm.sh`
- `scripts/phase32b_xclip_slurm.sh`
