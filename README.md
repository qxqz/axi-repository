# 블랙박스 영상 기반 교통사고 과실비율 자동 추정

블랙박스(dashcam) 영상을 입력받아 교통사고 과실비율(0~100%)을 자동으로 추정하는 딥러닝 파이프라인.

## 프로젝트 개요

- **데이터**: AI-Hub 교통사고 영상 데이터셋 (21,845건 Training / 2,207건 Validation)
  - 차대차 사고만 필터링 시 약 17,645건 Training
- **접근법**: 계층적 분류(사고유형 → 과실비율 매핑) + 직접 분류 헤드
- **최종 모델**: SlowFast 비디오 백본 + 계층적 분류 헤드 + head_neg 14-class 직접 분류
  - Phase 14 backbone (group_id split, MAE=19.82) 고정 → head_neg만 학습 → MAE=18.95

## 핵심 발견: Split 누수와 보정

Phase 20에서 feature_id 기준 split을 사용하면 같은 사고유형이 train/val에 모두 등장하여
MAE=7.33이라는 과적합된 수치가 나왔다. 이를 group_id 기준으로 교체하면 MAE=18.95로
떨어지며, 이것이 실제 성능이다. Phase 14의 group_id split(MAE=19.82)이 공정한 baseline.

| Split 기준 | feat_acc | MAE | 비고 |
|-----------|----------|-----|------|
| feature_id (누수) | 0.877 | 7.33 | 같은 feature가 train/val에 공존 |
| group_id (공정) | 0.707 | 18.95 | 그룹 단위 완전 분리 |

## 프로젝트 구조

```
src/
├── data/              # 데이터 로더 (VideoHierarchicalDataset)
├── models/            # 모델 정의 (SlowFast, FocalLoss 등)
├── training/          # 통합 학습 유틸리티
├── rag/               # RAG 유사사례 검색
├── ui/                # Gradio 데모 UI
├── utils/             # 유틸리티
├── legacy/            # Phase 10~17 개별 학습 스크립트 (실험 이력)
├── train.py           # 통합 학습 스크립트 (config 기반)
└── evaluate.py        # 테스트셋 평가 스크립트
configs/               # YAML 설정 파일
scripts/               # Slurm 배치 스크립트
docs/
├── notes/             # Phase별 실험 노트 (8개 카테고리)
└── experiments/       # 상세 실험 로그
```

## 환경 설정

```bash
conda create -n axi python=3.10
conda activate axi
pip install -r requirements.txt
```

> PyTorch는 CUDA 버전에 맞게 설치: https://pytorch.org/get-started/locally/

## 사용법

### Stage 1: Backbone 학습 (전체 모델)

```bash
python src/train.py --config configs/phase14_slowfast.yaml
```

### Stage 2: head_neg 직접 분류 학습 (backbone freeze)

```bash
python src/train.py --config configs/phase20_head_neg.yaml
```

### 평가 (공식 Validation = test set)

```bash
python src/evaluate.py \
    --config configs/phase14_slowfast.yaml \
    --checkpoint outputs/checkpoints/phase20/best_mae.pt
```

Slurm 클러스터 환경:
```bash
sbatch scripts/train_slurm.sh
```

## 실험 히스토리

37단계의 체계적 실험을 통해 모델을 개선. 주요 마일스톤:

| Phase | 접근법 | MAE | 비고 |
|-------|--------|-----|------|
| 1-5 | 규칙 기반 (CV feature scoring) | - | |
| 6-9 | EfficientNet → SlowFast 백본 | - | |
| 14 | SlowFast + Oracle GT conditioning | **19.82** | group_id split, 공정 baseline |
| 20 | head_neg 14-class 직접 분류 | **18.95** | Phase 14 backbone freeze + head_neg |
| 20 | (feature_id split — 누수) | 7.33 | split 누수 발견 후 폐기 |
| 26 | RAG KB Oracle (GT 쿼리) | **17.07** | KB Leave-One-Out, GT 메타데이터 전제 |
| 27-28 | RAG E2E (비전 모델 쿼리) | 28.30 | 쿼리 보강 후 최선, Phase 14 미달 |
| 33-37 | VLM 텍스트 기반 파이프라인 | 26~27 | InternVL3/Qwen2.5-VL |

## 핵심 발견: RAG는 정답을 알 때만 작동한다

434개 사고유형을 KB로 구축하고 BM25+FAISS 하이브리드 검색을 적용하면,
GT 메타데이터(oracle) 쿼리에서 MAE=17.07로 프로젝트 최고 성능을 기록했다.
그러나 비전 모델 예측을 쿼리로 대체하면 성능이 급락한다.

| 조건 | MAE | 비고 |
|------|-----|------|
| RAG Oracle (GT 쿼리) | **17.07** | KB Leave-One-Out, 프로젝트 최고 |
| RAG E2E baseline (비전 쿼리) | 40.25 | CLIP+SlowFast 예측 → 쿼리 오염 |
| RAG E2E + 쿼리 보강 | 28.30 | Top-K 가중평균 + 키워드 enrichment |
| RAG E2E + full_gt | 27.33 | GT로도 oracle과 10pt 격차 |
| Phase 14 SlowFast (단독) | 19.82 | RAG 없이 단독으로 더 나은 성능 |

Oracle과 E2E 사이의 23pt 격차는 비전 모델의 부정확한 예측이 쿼리를 오염시키기 때문이다.
쿼리 보강(28.30)으로 12pt를 줄였지만, Phase 14 단독(19.82)보다 여전히 나빠
RAG 접근의 근본적 한계를 확인했다.

자세한 실험 기록: [`docs/notes/`](docs/notes/)
