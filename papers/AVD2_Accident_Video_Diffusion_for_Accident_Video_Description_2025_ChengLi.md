# AVD2: Accident Video Diffusion for Accident Video Description

- **arXiv ID:** 2502.14801v3
- **연도:** 2025
- **1저자:** Cheng Li (Tsinghua University)
- **카테고리:** cs.CV

## 사용 데이셋

| 항목 | 내용 |
|---|---|
| **이름** | MM-AU (Multi-Modal Accident Understanding) + EMM-AU (synthetic) |
| **규모** | 실제: 8,399개 영상(147시간) → 합성: 2,000개 추가 생성 |
| **출처** | MM-AU: Ads-of-the-World, Cannes Lions, Video-Ads |
| **특징** | 액션(action), 원인(cause), 예방조치(avoidance) 텍스트 어노테이션 |
| **합성 데이터** | Open-Sora 1.2 기반 파인튜닝 후 4배 초해상도 (RRDBNet/Real-ESRGAN) 적용 |

---

## 핵심 방법론

### 2단계: 파인튜닝 + 품질 강화

**1단계: Synthetic Data 생성**
- Open-Sora 1.2를 MM-AU 전체로 파인튜닝
- 교통사고 비디오 스타일 학습
- 2,000개 고품질 합성 영상 생성
- RRDBNet으로 4배 초해상도 업샘플링 (품질 향상)

**2단계: 텍스트-비디오 정렬 강화**
- 선별된 2,000개 고품질 합성 영상으로 추가 파인튜닝
- 텍스트-비디오 정렬 개선

### ADAPT: Action-aware Driving Caption Transformer

**아키텍처**:
- 시각 백본: SwinTransformer (시계열 비디오 특징)
- 언어 백본: BERT (텍스트 임베딩)
- 디코더: 자기회귀 Transformer

**멀티태스크 출력**:
1. **Description** (액션+원인): "차량이 신호를 위반하고 보행자와 충돌했다"
2. **Avoidance** (예방조치): "감속하고 주의 깊게 교차로 진입"

### SCST: Self-Critical Sequence Training (강화학습)

**동작**:
- Greedy search(결정적) baseline 대비 생성 문장의 보상 계산
- CIDEr 점수 차이 기반 보상
- 강화학습으로 캡셔닝 품질 최적화 (자기비평)

---

## Experiment에서 시도한 다른 방법들

### Description 정확도 비교

| 방법 | 데이터셋 | 정확도 | 설명 |
|---|---|---|---|
| SeViLA | MM-AU | 89.02% | 기존 SOTA |
| ChatGPT-4o | MM-AU | 55.00% | VLM 직접 사용 |
| ADAPT (베이스) | MM-AU | 87.98% | 논문 모델 기저선 |
| **AVD2 (EMM-AU)** | **EMM-AU** | **90.12%** | **최고 성능** |

### Ablation Studies

| 구성 | Description | Avoidance | 설명 |
|---|---|---|---|
| ADAPT (기저선) | 87.98% | 68.54% | 파인튜닝 없음 |
| ADAPT + SCST | 89.15% | 69.23% | 강화학습 적용 |
| ADAPT + SR 증강 | 88.67% | 68.91% | 초해상도만 |
| **AVD2 (ADAPT + SCST)** | **90.12%** | **72.18%** | **Full 모델** |

### 데이터 증강 효과

| 전략 | Accuracy 향상 |
|---|---|
| SR(초해상도)만 | +0.69%p |
| EMM-AU(합성 비디오) | +2.14%p |
| SR + EMM-AU 결합 | **+2.58%p** |

---

## 강점

- **텍스트-비디오 생성 모델의 새로운 응용**: Diffusion 모델을 사고 데이터 증강에 최초 활용
- **높은 정확도**: ChatGPT-4o를 크게 능가 (90.12% vs 55.00%)
- **멀티태스크**: Description + Avoidance 동시 생성으로 원인과 예방책 모두 제시
- **데이터 부족 해결**: 합성 비디오로 실제 데이터 부족 문제 보완
- **강화학습 최적화**: SCST로 캡셔닝 품질 지속 개선

---

## 한계점

- **합성 영상 품질**: FID 117, VID 266으로 실제 영상과 여전히 도메인 갭 존재
- **데이터 출처 제약**: MM-AU가 광고(PSA) 영상 기반 → 실제 블랙박스와 차이
- **Avoidance 성능 미흡**: Description(90%) vs Avoidance(72%) 18%p 차이
- **예방책 다양성 부족**: 텍스트 길이 가변성으로 평가 불안정
- **3D/다중 에이전트 미지원**: 공간적 3D 상호작용, 여러 차량 간 상호작용 미분석
- **시간 추론 한계**: 비디오 기반이므로 사고 후 결과 분석만 가능 (예측 X)

---

## 과실비율 프로젝트 적용 가능성

**중간**: Description(원인 파악)은 유용하나, Avoidance(예방) 만이 과실 판단에 직결되지는 않음.

1. **사고 원인 자동 분류**: Description 출력을 구조화해 "신호 위반", "속도 위반", "안전거리" 등 카테고리로 자동 분류
2. **예방 불이행 판단**: Avoidance 결과에서 "본인이 취할 수 있었던 행동"을 도출 → 주의의무 위반의 근거
3. **영상 부족 보완**: 합성 데이터로 학습 데이터 증강 → 모델 일반화 능력 향상
4. **멀티모달 설명**: Description + Avoidance를 함께 제시하면 "누가 왜 과실인가" 설명 가능

**제약**: 현재 모델은 사건 기술(서술)만 하고, 법적 책임 할당은 별도 로직 필요
