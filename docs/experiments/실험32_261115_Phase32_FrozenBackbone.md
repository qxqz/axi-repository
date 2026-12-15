# [실험32] 261115 - Frozen Backbone 비교 실험

## 1. 개요 및 목적 (Why)
- **시도 배경**: Phase 31(VideoMAE-Base) fine-tuning이 MAE 20.4에서 정체, soft_mae curriculum 불안정
- **가설**: 더 큰/다른 pretrained backbone을 frozen feature extractor로 사용하면, head만 학습해도 Phase 14(19.82) 이상 달성 가능
- **참고**: backbone frozen이므로 VRAM 절약, 학습 속도 향상

## 2. 주요 변경 사항 (What)

### 실험 구성
| 실험 | backbone | visual_dim | num_frames | VRAM 예상 |
|------|----------|-----------|------------|----------|
| Phase 32a | VideoMAE-Large (304M) | 1024 | 16 | ~4GB |
| Phase 32b | X-CLIP-Base (150M) | 768 | 8 | ~2GB |

### 코드 변경
- `src/models/flexible_backbone_classifier.py`: 신규 — backbone 교체 가능한 frozen classifier
- `src/phase17_train.py`: `--backbone` 인자 추가, FlexibleBackboneClassifier 분기
- `scripts/phase32a_videomae_large_slurm.sh`: VideoMAE-Large 실험
- `scripts/phase32b_xclip_slurm.sh`: X-CLIP 실험

### 핵심 설계
- backbone 완전 frozen (`requires_grad=False`, 항상 `eval()`)
- `encode_visual()`에 `@torch.no_grad()` 적용
- head LR 1e-3 (backbone frozen이므로 Phase 31의 5e-4보다 높임)
- freeze_epochs=0, backbone_warmup_epochs=0 (warmup 불필요)
- 기존 head 구조(Head A/B/C), spatial feature, curriculum loss 모두 동일

## 3. 실험 결과 및 성능 (Results)

### Phase 32a (VideoMAE-Large)
- **Job ID**: 220025 (220024는 경로 오류로 실패)
- **제출 시각**: 2026-11-15
- **스크립트**: `scripts/phase32a_videomae_large_slurm.sh`
- **노드**: moana-u3, GPU 1개, 24h
- **로그**: `logs/220024-phase32a-vmae-large.out`
- **결과**: (학습 완료 후 기록)

### Phase 32b (X-CLIP-Base)
- **Job ID**: (제출 후 기록)
- **로그**: `logs/<JOB_ID>-phase32b-xclip.out`
- **결과**: (학습 완료 후 기록)

### 기준선
| Phase | backbone | MAE | feat_acc |
|-------|----------|-----|----------|
| 14 | SlowFast R50 (fine-tune) | 19.82 | 0.629 |
| 31 | VideoMAE-Base (fine-tune) | 20.40 | 0.681 |

## 4. 결론 및 향후 계획 (Next Step)
- **가설 검증 결과**: (학습 완료 후 기록)
- **다음 작업**: 결과에 따라 LoRA fine-tuning 또는 다른 backbone 검토
