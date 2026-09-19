# [실험 10] 260915 - FocalLoss + Curriculum soft MAE + Top-K 기반 HITL

## 1. 개요 및 목적 (Why)

### 시도 배경
- Phase 6~9에서 end-to-end 모델이 random baseline(MAE=27.0)을 지속 돌파 실패
- **전략 전환**: HITL (Human-in-the-Loop) — 모델은 Top-K 후보 제시, 사용자가 최종 선택
- 핵심 지표가 **Top-1 MAE → feature_top3_recall** 로 변경됨

### Phase 8 Eval Breakdown 진단 (Layer별 문제)

| 문제 | 증상 | 해당 feature |
|------|------|-------------|
| **Layer 1** | feat_acc≈0% | 역주행(MAE=64.78), 추월(53.82), 합류(66.25) |
| **Layer 2** | feat_acc 높은데 MAE 높음 | 추돌사고(feat_acc=95%, MAE=48.39) |
| **soft_mae** | =0.0 지속 | 전체 (Phase 8/9 공통) |
| **조기수렴** | best_epoch=2 | Phase 9 |

### 가설
- **FocalLoss**: 희소 feature(역주행 n≈69 등)에 높은 alpha → Layer 1 feat_acc 향상 → Top-K recall 향상
- **Curriculum soft MAE**: feat_acc≥40% 달성 후 점진 활성화 → NaN 없이 MAE 직접 학습 가능
- **feature 기반 오버샘플링**: WeightedSampler에 feature_id 빈도 보정 → 희소 클래스 노출 증가
- **Top-K 기준 저장**: best 모델 선정을 feat_top3_recall 기준으로 → HITL 목적에 최적화

---

## 2. 주요 변경 사항 (What)

### 2.1 Phase 9 → Phase 10 변경 요약

| 항목 | Phase 9 | Phase 10 |
|------|---------|---------|
| 모델 | MotionAwareSlowFast (flow) | **SlowFastHierarchicalClassifier** (flow 제거) |
| Loss | CrossEntropyLoss | **FocalLoss** (gamma=2.0, alpha=freq 기반) |
| soft MAE | w=0.0 (비활성) | **Curriculum** (feat_acc≥0.4 후 점진 활성화) |
| Sampler | group_id 기반 | **feature_id 빈도 보정 추가** |
| late_bias | 0.7 고정 | **Layer 1 실패군은 0.3** (전체 시퀀스) |
| 저장 기준 | MAE 최소 | **feat_top3_recall 최대** |
| patience | 7 | **10** |
| warm-start | Phase 9 없음 (from scratch) | **Phase 8 best.pt** |
| 평가 지표 | MAE, feat_acc | + **top3/5 recall, neg_coverage** |

### 2.2 변경 파일

| 파일 | 역할 |
|------|------|
| `src/phase10_train.py` | **신규** — 학습 파이프라인 |
| `scripts/phase10_train_car_slurm.sh` | **신규** — Full 학습 Slurm 스크립트 |
| `scripts/phase10_train_car_debug_slurm.sh` | **신규** — 디버그용 |

---

## 3. 실험 결과 및 성능 (Results)

### 3.1 Phase 8/9 비교 기준

| 지표 | Phase 8 | Phase 9 | 목표 (Phase 10) | **Phase 10-3 최종** |
|------|---------|---------|----------------|-------------------|
| MAE | 32.18 | 33.63 | — (2차 지표) | **23.70** |
| feat_top1_recall | 43.4% | 미측정 | — | **66.2%** |
| feat_top3_recall | ~75% | 미측정 | **> 85%** | **90.4%** ✅ |
| feat_top5_recall | — | — | — | **96.4%** |
| a_acc | ~23% | ~20% | — | **48.8%** |
| b_acc | ~20% | ~16% | — | **46.6%** |
| neg ±10 coverage (top-3³) | 74.2% | 미측정 | **> 80%** | **86.0%** ✅ |
| within_10 | — | — | — | **59.5%** |
| within_20 | — | — | — | **66.5%** |
| n_samples | — | — | — | 1,876 |

### 3.2 실험 이력

| Job ID | 구분 | 노드 | 결과 | 비고 |
|--------|------|------|------|------|
| ~~141514~~ | debug 확인 | moana-u2 | 취소 | 노드 변경으로 취소 |
| ~~141515~~ | debug 확인 | moana-u4 | 완료 | Epoch 10 best (feat_top3=0.6674), 이중 부스팅 문제 발견 |
| ~~141516~~ | Full 학습 | moana-u4 | **취소** | WeightedSampler 이중 부스팅 → feat_acc 하락 확인 후 취소 |
| ~~141620~~ | debug 재확인 | moana-u4 | 완료 | Epoch 1 feat_acc=0.421로 Curriculum 활성화 확인, 但 soft_mae 폭등 확인 |
| ~~141622~~ | Full 학습 | moana-u4 | **취소** (Ep10) | feat_top3=0.8257, neg_cov10=0.58 — a/b head 균등 FocalLoss 문제 확인 |
| ~~141802~~ | Eval (Val) | moana-u4 | **완료** | feat_top3=0.8302, neg_cov10=0.5797 (Phase 8=0.742 대비 -16%p) |
| ~~141823~~ | debug 재확인 | moana-u4 | **완료** | alpha 3줄 정상 확인, backbone warmup 흔들림은 Full에서 무시 가능 |
| ~~141827~~ | Full 학습 | moana-u4 | **타임아웃** | best: feat_top3=0.8539, MAE=31.51 (Ep14), 24h 초과 종료 |
| ~~141922~~ | Full 학습 (재개) | moana-u4 | **타임아웃** | 141827 체크포인트 warm-start, best: feat_top3=0.8715, MAE=27.96 (세션2 Ep10) |
| ~~142225~~ | Full 학습 (2차 재개) | moana-u4 | **타임아웃** | 141922 체크포인트 warm-start, best: feat_top3=0.8802, MAE=26.14 |
| **142424** | Full 학습 (3차 재개, Phase10-3) | moana-u4 | **완료** | 142225 체크포인트 warm-start, best: feat_top3=**0.9035**, MAE=**23.70** (Ep10) |

---

## 4. 결론 및 향후 계획 (Next Step)

- **성공 기준 달성**:
  - feat_top3_recall > 85% → **90.4%** ✅
  - neg ±10 coverage (top-3³) > 80% → **86.0%** ✅
  - MAE random baseline(27.0) 돌파 → **23.70** ✅

- **남은 한계**:
  - a/b_acc 48%대 수렴 — Soft Embedding 노이즈 conditioning 한계
  - HITL에서 Head B/C 미활용 — feature 선택 후 hierarchy 룩업만 수행
  - → **Phase 11**로 GT-Conditioned A/B Head 재설계

---

**상태**: 완료 (Phase 10-3, Job 142424, MAE=23.70, feat_top3=0.9035)
**담당자**: Claude Code AI
**마지막 업데이트**: 2026-09-20
