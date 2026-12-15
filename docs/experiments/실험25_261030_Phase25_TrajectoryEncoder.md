# [실험25] 261030 - Phase 25 Trajectory Temporal Encoder

## 1. 개요 및 목적 (Why)
- **시도 배경**: Phase 14(MAE=19.82) 이후 10번의 실험에서 경신 실패. Oracle 실험으로 feature 분류(feat_acc ~0.70)가 병목임을 확인. 현재 모델은 정적 프레임 appearance만 사용하여 차량 동적 패턴을 캡쳐하지 못함.
- **가설**: GT bbox 시계열을 1D-CNN으로 인코딩하면, 차량 움직임(궤적, 속도, 상대 거리 변화)을 temporal dynamics 보존 상태로 모델에 전달할 수 있어 feat_acc가 향상되고 MAE가 개선될 것.
- **Phase 22와의 차이**: Phase 22는 bbox 20-dim 요약 통계(MAE=20.21, 실패). 이번엔 시계열 자체를 인코딩.

## 2. 주요 변경 사항 (What)
- **코드/설정 변경점**:
  - `src/models/trajectory_encoder.py` (신규): extract_trajectory_sequence() + TrajectoryEncoder(1D-CNN)
  - `src/models/slowfast_classifier.py`: traj_seq_dim 파라미터 추가, forward에 traj_seq 처리
  - `src/phase25_train.py` (신규): VideoTrajDataset, Phase 14 warm-start
  - 입력 시계열: (T=16, 17채널) — A/B차 bbox(10d) + derived(rel_dist, rel_dx/dy, velocity 7d)
  - TrajectoryEncoder: Conv1d(17→32→64→64) + AdaptiveAvgPool + Linear → (B, 64)
  - Head 입력 차원: +64 (traj_proj)
- **학습 전략**: freeze_epochs=5 (backbone 동결, traj_encoder+heads 집중), lr_traj=1e-3
- **사용한 Slurm 스크립트**: `scripts/phase25_train_slurm.sh`

## 3. Job 기록

### Job 151983 (2026-10-30)
- **제출 시각**: 2026-10-30
- **사용 스크립트**: `scripts/phase25_train_slurm.sh`
- **주요 변경**: Phase 25 초기 실행
- **예상 완료**: 최대 24시간 (moana-u3, GPU 1개)
- **로그 경로**: `logs/151983-phase25-traj.out`
- **결과 경로**: `outputs/checkpoints/phase25_car/`, `outputs/phase25_car_eval.json`

## 4. 실험 결과 및 성능 (Results)
- **주요 지표**: (대기 중)
- **목표**: Phase 14 MAE=19.82 경신 (MAE < 19.5)

## 5. 결론 및 향후 계획 (Next Step)
- (결과 확인 후 작성)
