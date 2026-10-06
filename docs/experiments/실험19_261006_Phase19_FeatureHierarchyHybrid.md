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
| 145940 | phase19 eval | 2026-10-06 | 대기 | 3전략 비교 |

### 주요 지표 (Metrics)

(실험 결과 대기 중)

- 기준선:
  - Phase 14 end-to-end: MAE=19.82
  - Phase 18 Oracle (GT feature): MAE=0.27
  - Phase 18 CV only: MAE=31.98

### 예상
- Top-1 (acc≈0.70): MAE ~8-12
- Top-3 weighted (recall≈0.90): MAE ~5-10

## 4. 결론 및 향후 계획 (Next Step)

- **가설 검증 결과**: (대기 중)
- **성공 시**: feature 분류 정확도를 더 올리는 방향 (feature 그룹 축소, 앙상블 등)
- **실패 시**: feature 내 leaf 간 과실비율 분산이 큰 경우 분석 필요
