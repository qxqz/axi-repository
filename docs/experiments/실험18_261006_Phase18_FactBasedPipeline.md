# [실험18] 261006 - Phase 18: Modular Fact-Based Pipeline

## 1. 개요 및 목적 (Why)

- **시도 배경**: Phase 6~17 end-to-end 딥러닝(SlowFast MAE=19.82, VideoMAE MAE=23.09) plateau 확인. 영상만으로 173개 leaf type 직접 분류는 불가능한 행동(신호, 비보호 좌회전 등)이 너무 많아 ceiling 존재.
- **가설**: 영상에서 관찰 가능한 fact만 추출하고, 교통법규 도메인 규칙으로 추론하면 기존 대비 해석 가능하고 확장 가능한 파이프라인 구축 가능. HITL 통합 시 MAE 대폭 감소 기대.
- **기준선**: Phase 14 best MAE=19.82 (end-to-end SlowFast)

## 2. 주요 변경 사항 (What)

### 새로운 아키텍처
- **end-to-end 분류 → 모듈식 fact 추출 + 규칙 엔진** 으로 전환
- Scope: 차대차 사고만 (143 leaf)

### 신규 모듈
- **`src/models/rule_engine.py`**: `RuleEngine` + `FactBundle`
  - rules.json 규칙 테이블 기반 leaf 스코어링
  - 파생 fact 추론 (신호 역추론 등)
  - confidence 계산 + unresolved_facts 반환
- **`src/models/fact_extractor.py`**: `FactExtractor`
  - FeatureScorer + PriorityDetector 통합 오케스트레이터
- **`configs/rules.json`**: 33개 fact→keyword 매핑 규칙
  - 추돌/신호/모션/중앙선/priority/상대차방향/대로소로 등 커버
- **`src/phase18_eval.py`**: 평가 스크립트 (place/feature별 MAE breakdown)

### 키워드 커버리지 분석
| 구분 | leaf 수 | 비율 | 커버 방법 |
|------|---------|------|-----------|
| 신호 무관 (CV+트래킹) | 106 | 74% | 직진/좌회전/우회전/추돌/중앙선/진로변경/선후행 |
| 신호 관련 | 37 | 26% | 자차 신호 감지→역추론 + HITL fallback |

### 사용 Slurm 스크립트
- `scripts/phase18_eval_slurm.sh`

## 3. 실험 결과 및 성능 (Results)

### Job 제출 기록

| Job ID | 구분 | 제출일 | 결과 | 비고 |
|--------|------|--------|------|------|
| 145816 | phase18 eval | 2026-10-06 | **실패 (0건)** | video_label 중첩구조 접근 버그 → 필터링 0건 |
| 145921 | phase18 eval (재) | 2026-10-06 | 대기 | 버그 수정 후 재제출 |

### 주요 지표 (Metrics)

(실험 결과 대기 중)

- 기준선:
  - Phase 14 best: MAE=19.82 ← 비교 대상
  - Phase 5 label mode: MAE≈0.28 (라벨 직접 사용, upper bound)
  - Phase 5 CV mode: MAE≈27.92 (기존 CV만)

## 4. 결론 및 향후 계획 (Next Step)

- **가설 검증 결과**: (대기 중)
- **Step 1 성공 시**: Step 2 Object Tracking 추가 → opponent_trajectory fact
- **Step 1 실패 시**: 규칙 테이블 확장/가중치 조정
- **장기 목표**: Step 4 HITL 통합 시 MAE < 12
