# [실험20] 261007 - Phase 20: neg_a 직접 14-class 분류 Head 학습

## 1. 개요 및 목적 (Why)

- **시도 배경**: Phase19에서 feature → mean_neg_a lookup이 실패(MAE=30.16). 같은 feature 내 leaf 간 spread가 60~100으로 평균 전략 불가. 하지만 neg_a 값 자체는 14개 유니크값([0,10,20,25,30,35,40,45,50,60,70,80,90,100])으로 이산적 → 직접 분류 가능성.
- **가설**: Phase14 backbone을 freeze하고, visual + group_embed → head_neg(14-class) 분류 head만 학습하면, 3단 lookup 없이도 과실비율을 직접 예측 가능.
- **기준선**: Phase 14 MAE=19.82 (3단 lookup)

## 2. 주요 변경 사항 (What)

### 코드/설정 변경점
- `src/models/slowfast_classifier.py`: `head_neg` (Sequential: Dropout→Linear(→256)→ReLU→Linear(→14)) 추가
- `src/phase20_train.py`: 신규 학습 스크립트
  - Phase14 checkpoint warm-start
  - 전체 모델 freeze, `head_neg`만 학습 (trainable params만 분리)
  - neg_a 14-bin CrossEntropyLoss (class weight 불균형 보정)
  - ReduceLROnPlateau(patience=5, factor=0.5)
  - 3가지 동시 비교: direct / 3단 lookup / 앙상블
- `scripts/phase20_train_slurm.sh`: Slurm 스크립트

### 사용 Slurm 스크립트
- `scripts/phase20_train_slurm.sh`

## 3. 실험 결과 및 성능 (Results)

### Job 제출 기록

| Job ID | 구분 | 제출일 | 노드 | 소요시간 | 결과 |
|--------|------|--------|------|----------|------|
| 145953 | phase20 train | 2026-10-07 00:06 | moana-u3 | 21h 34m | **완료** |

### 주요 지표 (Metrics)

| 방법 | MAE | neg_acc | within_5 | within_10 |
|------|-----|---------|----------|-----------|
| **Direct (head_neg)** | **7.33** (Ep28) | 0.8387 | 0.8451 | 0.8703 |
| 3단 Lookup | 7.78 | — | — | — |
| Ensemble (50:50) | 7.37 | — | — | — |

- feat_acc: 0.8767
- **Phase 14(19.82) 대비 MAE 63% 개선!**

### 학습 곡선
- Ep1~15: MAE 8~12 범위, 점진적 하락
- Ep25: LR decay 발동 → loss 급감 (0.78→0.68)
- Ep26~28: MAE 7.3~7.7 안정화
- Ep29~30: 소폭 반등 (7.71~8.23, 과적합 전조)
- Best: **Ep28, MAE=7.33**

### 로그/체크포인트 위치
- Slurm Log: `logs/145953-phase20-neg.out` (원격)
- Checkpoint: `outputs/checkpoints/phase20/best_mae.pt`
- Summary: `outputs/phase20/phase20_summary.json`

## 4. 결론 및 향후 계획 (Next Step)

- **가설 검증 결과**: ✅ **대성공**
- **시사점**:
  - 3단 분류(feature→a_progress→b_progress→leaf→neg_a)를 우회하고, **visual feature에서 neg_a를 직접 분류**하는 것이 훨씬 효과적
  - Phase19의 실패(feature별 mean 사용)와 달리, 모델이 visual cue에서 직접 과실비율 구간을 학습함
  - backbone freeze + head만 학습(~30 epoch)으로 빠르게 수렴
  - 3단 lookup(MAE=7.78)과 direct(MAE=7.33)가 비슷한 수준 → 앙상블 효과 제한적(7.37)
- **다음 작업**:
  - Validation split에서의 결과이므로, 별도 Test set 평가 필요
  - backbone unfreeze + fine-tune으로 추가 개선 가능성 검토
  - within_5=84.5% → 나머지 15.5% 오차 원인 분석 (어떤 사고 유형에서 틀리는지)
