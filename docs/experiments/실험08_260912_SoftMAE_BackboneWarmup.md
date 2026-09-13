# [실험 08] 260912 - Soft MAE Loss + Backbone Warmup

## 1. 개요 및 목적 (Why)

### 시도 배경
- Phase 7 (SlowFast + 계층적 헤드, Job 140956) 결과: **MAE=31.76** (random baseline 27.0 초과)
  - 원인 1: loss↓/MAE↑ 괴리 — CE 3개 합산 loss가 최종 negligence MAE와 disentangled
  - 원인 2: unfreeze 후 feat_acc 발산 (45%→22%) — backbone lr=1e-4 과다
  - 원인 3: Teacher Forcing train/inference gap — a_acc/b_acc 20~23%에 수렴

### 가설
1. **Soft Embedding** (Teacher Forcing 제거): feat_probs @ embedding.weight로 교체 → a/b_acc +10~15%p 기대
2. **Soft MAE Loss** (λ=0.1): expected_neg_a를 differentiable하게 계산 → loss/MAE 동기화
3. **Backbone Warmup**: unfreeze 후 backbone lr 0→5e-5 점진 증가 → feat_acc 발산 방지

목표: **MAE ≤ 25** (단기), **MAE ≤ 15** (최종)

### 근거
- Soft Embedding: GUMBEL-Softmax / differentiable argmax 계열 기법의 응용
- Soft MAE supervision: neg_a_table을 사전 구성하여 미분 가능한 negligence 추정

---

## 2. 주요 변경 사항 (What)

### 2.1 아키텍처 변경 (Phase 7 → Phase 8)

| 항목 | Phase 7 | Phase 8 |
|------|---------|---------|
| Head B/C conditioning | GT feature_id (teacher forcing) | feat_probs @ embedding.weight (soft) |
| Loss | CE×3 합산 | CE×3 + λ*L1_soft_mae |
| backbone lr | 1e-4 | 5e-5 (절반) |
| freeze_epochs | 5 | 7 |
| backbone warmup | 없음 | unfreeze 후 3 epoch 선형 증가 |
| patience | 5 | 7 |
| epochs | 30 | 40 |

### 2.2 neg_a_table 구성

```
neg_a_table[fid, aid] = mean(negligence_A | feature_id=fid, a_progress_id=aid)
크기: (num_features=61, num_a_progress=180) — density ≈ 1.7%
```

Soft MAE loss:
```
feat_probs = softmax(logits_feature_raw)       # (B, 61)
a_probs = softmax(logits_a_raw)                # (B, 180)
expected_neg_row = feat_probs @ neg_a_table    # (B, 180)
expected_neg_a = (expected_neg_row * a_probs).sum(dim=1)  # (B,)
L_soft = L1(expected_neg_a, gt_neg_a)
```

### 2.3 변경 파일

| 파일 | 역할 |
|------|------|
| `src/models/slowfast_classifier.py` | neg_a_table 추가, soft embedding 도입 |
| `src/phase8_train.py` | 학습 파이프라인 (신규) |
| `scripts/phase8_train_slurm_debug.sh` | Debug 제출 스크립트 |
| `scripts/phase8_train_slurm.sh` | Full 제출 스크립트 |

---

## 3. 실험 결과 및 성능 (Results)

### 3.1 Phase 7 최종 결과 (비교 기준)

| 지표 | Phase 7 결과 | random baseline |
|------|-------------|----------------|
| MAE | **31.76** | 27.0 |
| feat_acc | 42.9% (best epoch 4) | - |
| a_acc | 22.7% | - |
| b_acc | 20.2% | - |
| Best epoch | 4/30 | - |

### 3.2 Phase 8 실험 이력

| Job ID | 구분 | 결과 | 비고 |
|--------|------|------|------|
| 141071 | Debug | 완료 | MAE=31.36, feat_acc=50%, a_acc=40.9% — FutureWarning(hierarchy_index pickle) 확인 |
| 141072 | Debug | 완료 | weights_only=True 수정 확인 — FutureWarning 제거됨 |
| **141073** | Full | **중단** | Epoch 13 MAE=32.88, best epoch 11(MAE=32.18) — random baseline 초과로 중단 |
| **141121** | Eval Breakdown | 완료 | feature별 spatial/temporal 분류 MAE 분석 — spatial MAE=19.62, temporal MAE=39.17 |
| **141131** | Full (차대차) | 실행 중 | 차대차 전용(9,390샘플, 37-way feature), 2026-09-13 제출, 로그: `logs/141131-phase8-car-full.out` |

---

## 4. 결론 및 향후 계획 (Next Step)

### 4.1 가설 검증 결과
- 실행 예정

### 4.2 다음 작업
- Job 141121 (Eval Breakdown) 결과 확인
  - feature별 spatial / temporal / mixed MAE 비교
  - 모델이 어떤 유형의 feature를 못 맞히는지 파악
  - 결과: `outputs/eval_breakdown/feature_breakdown.csv`, `eval_breakdown.json`
- 분석 결과 기반으로 다음 실험 방향 결정

---

**상태**: 141073 Full job 중단, 141121 Eval Breakdown 실행 중
**담당자**: Claude Code AI
**마지막 업데이트**: 2026-09-13
