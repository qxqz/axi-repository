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

## 3-2. Ablation: val split 공정 비교 (Job 146361)

| Job ID | 구분 | 제출일 | 노드 | 비고 |
|--------|------|--------|------|------|
| 146361 | phase20 ablation | 2026-10-08 | moana-u3 | eval-only, 3 mode 순차 |

### 목적
Phase 20 MAE=7.33의 개선이 진짜인지, val split 차이(group_id vs feature_id) 때문인지 분리 검증.
- Phase 20의 mae_lookup=7.78 vs Phase 14의 MAE=19.82: 동일 frozen 모델인데 다름 → split 의심

### 3가지 Mode
1. **fair_p14_on_p20split**: Phase14 ckpt + Phase20 feature_id split → 3단 lookup MAE만
2. **fair_p20_on_p14split**: Phase20 ckpt + Phase14 group_id split → direct + lookup MAE
3. **random_head_neg**: Phase14 ckpt(head_neg random) + Phase20 split → baseline

### 결과 (Job 146361 완료, 30분 소요)

| Mode | Checkpoint | Split | MAE lookup | MAE direct | feat_acc | a_acc | val_n |
|------|-----------|-------|-----------|-----------|---------|-------|-------|
| fair_p14_on_p20split | Phase14 | feature_id | **7.78** | — | 0.877 | 0.819 | 1866 |
| fair_p20_on_p14split | Phase20 | group_id | **19.82** | **18.95** | 0.707 | 0.549 | 1876 |
| random_head_neg | Phase14 | feature_id | 7.78 | 38.66 | 0.877 | 0.819 | 1866 |

### 핵심 발견
- **Phase14 모델을 Phase20 split으로 평가 → mae_lookup=7.78**: split만 바꿔도 MAE가 19.82→7.78
- **Phase20 모델을 Phase14 split으로 평가 → mae_direct=18.95**: head_neg의 실제 개선은 0.87뿐
- feature_id 기준 split은 같은 feature 내에서 train/val 분할 → feat_acc 0.877로 뻥튀기 (data leakage)
- group_id 기준에서 feat_acc=0.707 → 현실적 수치

## 4. 결론 및 향후 계획 (Next Step)

- **가설 검증 결과**: ❌ **MAE=7.33은 split artifact. 실제 MAE≈18.95**
- **시사점**:
  - feature_id 기준 stratified split은 data leakage에 가까운 효과를 낳음
  - head_neg 직접 분류는 3단 lookup 대비 0.87 소폭 개선 (19.82→18.95)
  - **Phase 14의 MAE=19.82가 여전히 공정 기준선**
- **교훈**: split 방식 변경 시 반드시 cross-split 검증 필수
- **다음 작업**:
  - group_id split 기준으로 head_neg 재학습 후 공정 비교
  - 또는 별도 Test set(2.Validation/) 사용한 최종 평가
