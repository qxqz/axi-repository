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

| Job ID | 구분 | 결과 | 비고 |
|--------|------|------|------|
| **141311** | flow 전처리 | **실행 중** | `phase9_extract_flow_slurm.sh`, 2026-09-14 제출, 최대 12h |
| (예정) | Full (차대차) | - | `phase9_train_car_slurm.sh`, 141311 완료 후 제출 |

---

## 4. 결론 및 향후 계획 (Next Step)

- **Step 1**: flow 전처리 job 제출 (`sbatch scripts/phase9_extract_flow_slurm.sh`)
- **Step 2**: 전처리 완료 후 학습 job 제출 (`sbatch scripts/phase9_train_car_slurm.sh`)
- **Step 3**: eval breakdown으로 Layer 1/2 개선 확인
- **성공 기준**:
  - MAE < 27 (random baseline 돌파)
  - 역주행/추월 feat_acc > 20%
- **실패 시 대안**:
  - Phase 9-B: Depth Anything V2 추가 (depth_dir 지정)
  - RAFT-Small 전환 (VRAM 절약)
  - flow_size=32 축소 (저장 공간 절약)

---

**상태**: 전처리 job 제출 대기
**담당자**: Claude Code AI
**마지막 업데이트**: 2026-09-14
