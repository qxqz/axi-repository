# [실험19] 261006 - Phase 19: SlowFast Feature Head + Hierarchy Lookup 하이브리드

## 1. 개요 및 목적 (Why)

- **시도 배경**: Phase18 Oracle 평가에서 GT feature만 알면 MAE≈0.27 확인. Phase14 SlowFast의 feat_top3_recall=0.90인데, 기존에는 feature→a_progress(159)→b_progress(147) 3단 분류 후 leaf lookup → 조합 폭발로 MAE=19.82 ceiling.
- **가설**: a/b progress head를 건너뛰고, feature head만으로 hierarchy에서 해당 feature의 leaf 과실비율 평균을 직접 반환하면 MAE를 대폭 낮출 수 있다.
- **기준선**: Phase 14 MAE=19.82 (end-to-end), Phase 18 Oracle MAE=0.27 (GT feature)

## 2. 주요 변경 사항 (What)

### 새로운 접근
- Phase14 checkpoint 재사용 (학습 없음, 추론만)
- **feature head 출력만 사용**, a/b progress head 완전 무시
- feature top-K → hierarchy lookup → 과실비율 직접 반환

### 3가지 전략 비교
- **top1**: argmax feature → 해당 (group, feature)의 mean_neg_a
- **top3_weighted**: softmax(top3) × 각 feature의 mean_neg_a
- **top5_weighted**: softmax(top5) × 각 feature의 mean_neg_a

### 신규 파일
- `src/phase19_eval.py`
- `scripts/phase19_eval_slurm.sh`

### 사용 Slurm 스크립트
- `scripts/phase19_eval_slurm.sh`

## 3. 실험 결과 및 성능 (Results)

### Job 제출 기록

| Job ID | 구분 | 제출일 | 결과 | 비고 |
|--------|------|--------|------|------|
| 145940 | phase19 eval | 2026-10-06 | 실패 (ckpt key 오류) | model_state_dict → model_state |
| 145941 | phase19 eval | 2026-10-06 | 실패 (forward 반환) | Dict 반환인데 tuple unpack |
| 145942 | phase19 eval | 2026-10-06 | **완료** | 3전략 비교 |

### 주요 지표 (Metrics)

| 전략 | MAE_A | within_5 | within_10 | within_20 |
|------|-------|----------|-----------|-----------|
| top1 | **30.16** | 0.2054 | 0.2773 | 0.3995 |
| top3_weighted | 30.34 | 0.1716 | 0.2305 | 0.3458 |
| top5_weighted | 30.37 | 0.1698 | 0.2340 | 0.3388 |

- feat_top1_acc: 0.6837
- feat_top3_recall: 0.8951
- 기준선 Phase 14: MAE=19.82 → **대폭 퇴보**

### Feature별 MAE (top1, 치명적)
- 추돌사고: **50.83** (n=271, leaf neg_A range: 0~100)
- 추월사고: **46.99** (leaf 0~100)
- 노면표시위반: **48.67** (leaf 0~100)
- 상대차량 측면진입: **42.47** (leaf 0~100)

## 4. 결론 및 향후 계획 (Next Step)

- **가설 검증 결과**: ❌ **실패**
- **근본 원인**: 같은 feature 내 leaf 간 과실비율 spread가 60~100. feature만으로는 과실비율 특정 불가.
  - Oracle Level 1(MAE=0.27)은 GT neg_a 기준 최근접 leaf를 고르는 cheating이었음
  - 평균을 쓰면 "추돌사고" feature의 mean=60인데 GT가 0 또는 100 → error=40~60
- **결론**: a/b progress 분류는 필수. feature → hierarchy lookup 우회는 불가능.
- **교훈**: Oracle Level 1의 "최근접" 전략과 실제 "평균" 전략의 괴리를 사전에 검증했어야 함.
