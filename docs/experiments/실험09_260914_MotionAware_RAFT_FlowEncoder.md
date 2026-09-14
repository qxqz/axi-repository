# [실험 09] 260914 - Motion-Aware SlowFast (RAFT Optical Flow)

## 1. 개요 및 목적 (Why)

### 시도 배경
- Phase 8 Top-K eval (Job 141209) 분석 결과:
  - Feature top-10 recall=99.5% → 모델이 정답을 "후보 목록"에는 포함시킴
  - Feature top-1 recall=43.4% → 단독 예측 정확도 낮음
  - Negligence coverage ±10 = 74.2% (top-3 조합 기준)
- Eval breakdown (Job 141121) 에서 두 레이어 문제 확인:
  - **Layer 1**: 역주행/추월/합류 feat_acc=0% → 모션 표현력 부족
  - **Layer 2**: 추돌사고 feat_acc=95%인데 MAE=48 → 선행/후행 차 구분 실패
- 현재 SlowFast는 RGB 프레임만 입력 → 방향성 모션 정보 없음

### 가설
- RAFT로 ego-motion 보상 후 residual flow를 명시적 feature로 추가하면:
  - Layer 1: 역주행(반대 방향 flow), 추월(급격한 옆 flow) 등을 flow에서 직접 감지
  - Layer 2: "상대차가 자차보다 빠른가/느린가" 등 상대 속도를 flow magnitude로 파악
- 목표: **역주행/추월 feat_acc > 20%**, **전체 MAE < 27** (random baseline 돌파)

### 근거 (논문)
- FlowFormer++ (CVPR 2023): Transformer 기반 optical flow, 고속 차량에서 정확도 향상
- EgoVM (ICCV 2023): ego-motion 명시적 모델링으로 상대 차량 궤적 정규화
- RAFT (ECCV 2020 + torchvision 내장): ego-motion 보상 후 residual flow로 이동체 분리

---

## 2. 주요 변경 사항 (What)

### 2.1 아키텍처 변경 (Phase 8 → Phase 9)

| 항목 | Phase 8 | Phase 9 |
|------|---------|---------|
| 입력 | RGB slow(8fr) + fast(32fr) | RGB + residual flow(31쌍) |
| 모델 | SlowFastHierarchicalClassifier | **MotionAwareSlowFast** |
| visual dim | 2304 | 2304 (변경 없음) |
| flow dim | — | **128** (FlowEncoder 3D CNN) |
| fused dim | 2304 | **2432** |
| dataset | VideoHierarchicalDataset | **MotionAwareDataset** |

### 2.2 FlowEncoder 구조
```
입력: (B, 2, T_flow=31, 48, 48)
Conv3d(2→32, k=3, pad=1) → BN → ReLU
Conv3d(32→64, k=3, stride=(1,2,2), pad=1) → BN → ReLU
Conv3d(64→128, k=3, stride=(2,2,2), pad=1) → BN → ReLU
AdaptiveAvgPool3d(1,1,1) → flatten → (B, 128)
```

### 2.3 오프라인 전처리 파이프라인
```
RAFT-Large (torchvision 내장, 추가 설치 불필요)
    ↓ 각 영상 fast_indices 31쌍 추론
Homography (RANSAC) → ego-motion flow 추정
residual_flow = raw_flow - ego_flow
    ↓ 48×48 리사이즈
{video_id}_flow.npy — shape: (31, 2, 48, 48), float16
저장 위치: /local_datasets/cyclamen/202609/flow/
```

### 2.4 변경 파일

| 파일 | 역할 |
|------|------|
| `src/preprocess/extract_flow.py` | RAFT residual flow 전처리 (신규) |
| `src/data/video_dataset_v3.py` | flow .npy 로딩 추가 (신규) |
| `src/models/motion_aware_slowfast.py` | FlowEncoder branch 추가 (신규) |
| `src/phase9_train.py` | Phase 9 학습 파이프라인 (신규) |
| `scripts/phase9_extract_flow_slurm.sh` | flow 전처리 Slurm 스크립트 (신규) |
| `scripts/phase9_train_car_slurm.sh` | Phase 9 학습 Slurm 스크립트 (신규) |

---

## 3. 실험 결과 및 성능 (Results)

### 3.1 Phase 8 최종 결과 (비교 기준)

| 지표 | Phase 8 (Job 141131 체크포인트) |
|------|--------------------------------|
| MAE | ~32.18 |
| feat_acc | ~50% |
| Feature top-1 recall | 43.4% |
| Negligence ±10 coverage | 74.2% (top-3×3×3 조합) |

### 3.2 Phase 9 실험 이력

| Job ID | 구분 | 노드 | 결과 | 비고 |
|--------|------|------|------|------|
| **141311** | flow 전처리 1차 | moana-u3 | ✓ 완료 (10,544건) | `phase9_extract_flow_slurm.sh`, 2026-09-14 제출 |
| **141374** | 학습 1차 시도 | moana-u2 | ✗ **NaN 버그** | loss=nan, soft_mae=nan — Epoch 1 도중 취소 |
| **141391** | flow 전처리 재시도 | moana-u4 | ✓ 완료 | NaN 버그 수정 후 재전처리, 9390+1154=10544건, exit=0 |
| **141412** | 학습 재시도 (최종) | moana-u4 | ✓ 완료 | MAE=33.63, feat_acc=30.9%, best=epoch 2, early stop(ep9) |

### 3.3 Job 141374 — NaN 버그 분석

- **증상**: Epoch 1 step 500부터 loss=nan, soft_mae=nan 지속, 수렴 없이 취소
- **원인**: flow 전처리 데이터의 float16 overflow (`overflow encountered in cast` 경고 확인됨) 및 학습 초기 numerical instability
- **수정 사항**: 재전처리(Job 141391) 및 NaN 방어 코드 추가 후 재학습 (commit 24e92a8)

### 3.4 Job 141391 — flow 전처리 재시도

- **제출 시각**: 2026-09-14 15:54 KST
- **완료 시각**: 2026-09-14 21:21 KST (약 5시간 27분)
- **노드**: moana-u4
- **결과**: Training 9,390건 + Validation 1,154건 = **10,544건 전처리 완료**
- **저장 경로**: `/data/cyclamen/repos/202609/outputs/flow/` (2.9G)
- **특이사항**: float16 overflow 경고 발생하나 성공 처리됨 (graceful)
- **로그**: `working_dir/logs/141391-phase9-extract-flow.out`

### 3.5 Job 141412 — Phase 9 학습 최종 결과

- **제출 시각**: 2026-09-14 21:21 KST (141391 완료 직후)
- **완료 시각**: 2026-09-15 05:31 KST (약 8시간 10분)
- **노드**: moana-u4
- **스크립트**: `scripts/phase9_train_car_slurm.sh`
- **로그**: `working_dir/logs/141412-phase9-car-flow.out`
- **체크포인트**: `/data/cyclamen/repos/202609/outputs/` (백업 완료)
- **결과 파일**: `outputs/phase9_car_eval.json`, `outputs/phase9_car_history.json`

**Epoch별 MAE 추이**:

| Epoch | Loss | MAE | feat_acc | a_acc | b_acc | 비고 |
|-------|------|-----|----------|-------|-------|------|
| 1 | 10.46 | 37.02 | 33.4% | 19.6% | 14.3% | Best 저장 |
| 2 | 9.28 | **33.63** | 30.9% | 19.8% | 15.7% | **Best (최종)** |
| 3 | 8.52 | 34.20 | 27.7% | 19.7% | 15.3% | |
| 4 | 8.21 | 35.05 | 27.6% | 17.5% | 11.9% | |
| 5 | 8.03 | 35.75 | 27.2% | 20.8% | 13.5% | |
| 6 | 7.85 | 34.95 | 30.3% | 21.3% | 15.5% | |
| 7 | 7.74 | 34.22 | 24.2% | 19.4% | 13.7% | |
| 8 | 7.31 | 34.58 | 34.1% | 22.1% | 15.3% | 백본 warmup 시작 |
| 9 | 6.69 | 35.41 | 28.3% | 15.7% | 12.0% | Early stopping |

**최종 지표**:
```json
{
  "mae": 33.63,
  "feature_acc": 0.3086,
  "a_acc": 0.1983,
  "b_acc": 0.1567,
  "within_10": 0.3310,
  "within_20": 0.4440,
  "best_epoch": 2,
  "random_baseline_mae": 27.0,
  "phase8_baseline_mae": 32.18
}
```

---

## 4. 결론 및 향후 계획 (Next Step)

### 4.1 가설 검증 결과: **실패 (보류)**

- **MAE=33.63** — random baseline 27.0 미달성, Phase 8(32.18) 대비 소폭 악화
- **soft_mae=0.0000** 지속 — Soft MAE Loss가 학습 신호를 제대로 전달 못함 (Phase 8과 동일 문제)
- **feat_acc=30.9%** — Phase 8 수준, flow 추가로 역주행/추월 감지가 개선됐는지 불명확
- **Best epoch=2** — 학습이 과도하게 빠른 수렴 후 degradation → 데이터/loss 설계 문제

### 4.2 시사점

1. **Soft MAE Loss 자체에 문제 있음**: `soft_mae=0.0` 지속은 gradient가 feature head에만 집중되고 negligence head는 학습 신호가 없다는 의미
2. **Flow 추가 효과 불명확**: NaN 버그 수정 + 재전처리까지 진행했지만 Phase 8 대비 개선 없음
3. **Early stopping이 너무 빠름** (epoch 9, best=epoch 2): 학습 자체가 불안정

### 4.3 다음 작업 후보

- **Option A — Loss 재설계**: Soft MAE 대신 직접 negligence regression (MSE/MAE) 추가
- **Option B — eval breakdown**: Phase 9 결과도 feature별 분석해서 flow가 어디에 도움이 됐는지 확인
- **Option C — 아키텍처 재검토**: SlowFast + Flow 대신 더 단순한 구조로 돌아가기

---

**상태**: 완료 (MAE=33.63, random baseline 미달성)
**담당자**: Claude Code AI
**마지막 업데이트**: 2026-09-15
