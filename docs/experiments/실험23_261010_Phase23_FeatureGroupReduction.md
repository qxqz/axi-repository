# [실험23] 261010 - Phase 23: Feature 그룹 축소 (59 → 35)

## 1. 개요 및 목적 (Why)

- **시도 배경**: Phase 14 MAE=19.82가 10개 Phase(15~22) 동안 미경신. Oracle 분석(Phase 18)에서 feature만 맞추면 MAE≈0 확인 → feat_acc(0.69)가 최대 병목.
- **가설**: 59개 feature를 과실비율 패턴이 유사한 35개 그룹으로 축소하면 분류 난이도가 낮아져 fg_acc↑ → conditioning 개선 → a/b_acc↑ → MAE↓
- **기준선**: Phase 14 MAE=19.82 (feat_acc=0.69, feat_top3=0.88)

## 2. 주요 변경 사항 (What)

### 신규 파일
- **`configs/feature_groups.json`**: 59개 feature → 35개 그룹 매핑
  - 병합 기준: 동일 도메인(object/place) + 과실비율 범위 유사
  - 예: 추돌사고(0)+추돌(41) → G0, 역주행(3) → G2 (0 고정)
- **`src/tools/make_feature_groups.py`**: 그룹 매핑 자동 생성 스크립트
- **`src/phase23_train.py`**: Phase 14 기반 학습 스크립트

### 모델 수정 (`src/models/slowfast_classifier.py`)
- `__init__`: `feature_groups` 파라미터 추가
  - Head A 출력: 61 → 35 (fg_group 수)
  - `fg_to_feat_matrix` 버퍼: fg_probs → feat_probs 변환 (soft conditioning 유지)
  - `feat_to_fg` 버퍼: feature_id → fg_group_id 매핑
  - `fg_representative` 버퍼: fg_group → 대표 feature_id
  - `group_feature_mask`: (num_groups, 35) fg 마스크로 교체
- `forward()`: fg_group 모드 분기 추가
- `build_hierarchy_index()`: `feature_groups` 파라미터 지원

### 사용 Slurm 스크립트
- `scripts/phase23_train_slurm.sh`

## 3. 실험 결과 및 성능 (Results)

### Job 제출 기록

| Job ID | 구분 | 제출일 | 결과 | 비고 |
|--------|------|--------|------|------|
| 146631 | phase23 train | 2026-10-10 | **실패** (MAE=23.34) | Phase 14 warm-start, 35-way fg |

### 주요 지표 (Metrics)

| 지표 | Phase 23 | Phase 14 (기준) | 변화 |
|------|----------|----------------|------|
| **MAE** | **23.34** | **19.82** | +3.52 악화 |
| FG Group 정확도 | 0.7020 | — | (신규) |
| Feature 정확도 | 0.5922 | 0.69 | -0.098 하락 |
| A 정확도 | 0.4184 | — | oracle 0.6887 |
| B 정확도 | 0.4419 | — | oracle 0.6828 |
| Feature Top-3 | 0.9163 | 0.88 | +0.036 |
| ±10 이내 | 0.5741 | — | — |
| ±20 이내 | 0.6541 | — | — |

- 로그: `logs/146631-phase23-fg.out`

## 4. 결론 및 향후 계획 (Next Step)

- **가설 검증 결과**: 실패
- **시사점**: fg_group 정확도(0.70)는 Phase14 feat_acc(0.69)와 비슷하지만, 그룹→feature 변환 과정에서 feature 정확도가 0.59로 하락. 분류 난이도를 낮춰도 conditioning 정보 손실이 더 커서 최종 MAE 악화.
- **다음 작업**: 그룹 축소 접근 폐기. 다른 방향 탐색 필요.
