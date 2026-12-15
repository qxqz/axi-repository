# 블랙박스 영상 기반 교통사고 과실비율 자동 추정

블랙박스(dashcam) 영상을 입력받아 교통사고 과실비율(0~100%)을 자동으로 추정하는 딥러닝 파이프라인.

## 프로젝트 개요

- **데이터**: AI-Hub 교통사고 영상 데이터셋 (21,845건 Training / 2,207건 Validation)
- **접근법**: 계층적 분류(사고유형 → 과실비율 매핑) + 회귀 보정
- **최종 모델**: SlowFast 비디오 백본 + 계층적 분류 헤드 (Phase 20 fair split 기준 MAE=18.95)

## 프로젝트 구조

```
src/
├── data/              # 데이터 로더 (VideoHierarchicalDataset)
├── models/            # 모델 정의 (SlowFast, FocalLoss 등)
├── rag/               # RAG 유사사례 검색
├── ui/                # Gradio 데모 UI
├── utils/             # 유틸리티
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

### 학습

```bash
python src/train.py --config configs/phase20_slowfast_fair.yaml
```

Slurm 클러스터 환경:
```bash
sbatch scripts/train_slurm.sh
```

### 평가

```bash
python src/evaluate.py \
    --config configs/phase20_slowfast_fair.yaml \
    --checkpoint outputs/best_model.pt
```

## 실험 히스토리

37단계의 체계적 실험을 통해 모델을 개선. 주요 마일스톤:

| Phase | 접근법 | MAE |
|-------|--------|-----|
| 1-5 | 규칙 기반 (CV feature scoring) | - |
| 6-9 | EfficientNet → SlowFast 백본 | - |
| 14 | SlowFast + Oracle 상한선 확인 | 19.82* |
| 20 | Fair split 적용 (누수 제거) | **18.95** |
| 33-37 | VLM 텍스트 기반 파이프라인 | 26~27 |

\* Phase 14는 train/val split에 누수가 있었음. Phase 20에서 fair split 적용 후 보정.

자세한 실험 기록: [`docs/notes/`](docs/notes/)
