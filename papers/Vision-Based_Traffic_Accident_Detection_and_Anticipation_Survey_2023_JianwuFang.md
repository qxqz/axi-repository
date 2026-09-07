# Vision-Based Traffic Accident Detection and Anticipation: A Survey

- **arXiv ID:** 2308.15985v1
- **연도:** 2023
- **1저자:** Jianwu Fang (Chang'an University / National University of Singapore)
- **카테고리:** cs.AI

## 사용 데이터셋

| 항목 | 내용 |
|---|---|
| **이름** | 31개 공개 벤치마크 리뷰 |
| **규모** | 논문별 수백~수만 샘플 (다양함) |
| **출처** | A3D, DoTA, CCD, DADA, DADAAI, SUTD-TrafficQA, DAD, CADP, EPIC-Kitchens 파생 등 |
| **특징** | 감시카메라·대시캠·드론·자율주행 차량 다각도 포함 |
| **구분** | Traffic Anomaly(이상) vs Traffic Accident(사고 = 충돌 필수) 명확 구분 |

---

## 핵심 방법론 (서베이 분류 체계)

### Vision-TAD (Traffic Accident Detection)

**세 가지 학습 패러다임**:

1. **감독학습 (Supervised)**
   - SSAD (Single Shot Spatio-temporal Action Detection)
   - 3D CNN (C3D, I3D, SlowFast)
   - Graph Neural Networks (GNN)
   - 문제점: 대규모 라벨 데이터 필요

2. **반지도/약지도 (Semi-supervised / Weakly-supervised)**
   - 비디오 수준 라벨만 사용 (프레임 수준 라벨 불필요)
   - 자기지도학습 (Self-supervised)
   - 문제점: 여전히 일부 라벨 필요

3. **비지도 (Unsupervised)**
   - Autoencoder 기반 재구성 오류 (Reconstruction Error) 검출
   - ConvLSTM-AE, 예측 오류 기반 방법
   - 문제점: 성능이 상대적으로 낮음

### Vision-TAA (Traffic Accident Anticipation)

**세 가지 접근법**:

1. **시간-공간 관계 모델링**
   - LSTM, GRU (시간축)
   - 그래프 신경망 (공간 관계)
   - Transformer (전역 의존성)

2. **불확실성 기반**
   - 확률적 모델
   - Epistemic vs Aleatoric 불확실성 구분

3. **드라이버 어텐션 기반**
   - 드라이버 시선 추적
   - 인지 오류(Cognitive Error) 분석
   - 예: DADA 데이터셋의 시선 어노테이션 활용

---

## Experiment에서 다룬 주요 방법 비교

### TAD 방법론 비교 (정성적)

| 방법론 | 강점 | 약점 |
|---|---|---|
| 3D CNN | 높은 정확도 | 계산 비용 |
| LSTM 기반 | 시간 의존성 | 장거리 시퀀스 학습 어려움 |
| Graph NN | 객체 상호작용 모델링 | 그래프 구축 비용 |
| 강화학습 | 최적 정책 학습 | 수렴 느림 |

### TAA 성능 비교 (벤치마크별)

**SUTD-TrafficQA**:
- 기존 방법: mAP 30~40%
- 최고 성능: 50% 대

**DAD (Dashcam Accident Dataset)**:
- 사고 탐지: AP 60~70%
- 사고 예측(TTA 기준): 2~3초 전 예측

### OOD(Out-of-Distribution) 관점

논문은 사고의 특성을 불확실성 관점에서 재해석:
- **Aleatoric (데이터 노이즈)**: 악천후, 촬영 각도 변화
- **Epistemic (모델 불확실성)**: 사고 희귀성, 시각적 편차

---

## 강점

- **최초 전면 서베이**: Vision-TAD/TAA를 포괄적으로 리뷰
- **31개 벤치마크 정보**: 다운로드 링크·평가 메트릭·데이터셋 속성 상세 제공
- **문제 재해석**: OOD, 불확실성, 데이터 불균형을 이론적 틀로 명확화
- **차별화된 개념**: TAD vs TAA, Anomaly vs Accident 명확 구분

---

## 한계점

- **시간 기준**: 2023년 초 기준 → MLLM/LLM 기반 방법 미포함
- **통합 프레임워크 부재**: 벤치마크 간 통일된 평가 지표 없음
- **실환경 배포**: 연산 복잡도, 실시간성, 프라이버시 논의 제한적
- **인과 분석 미흡**: 사고 원인 규명 (왜 발생했는가)에 대한 심화 논의 부족

---

## 과실비율 프로젝트 적용 가능성

**중간-높음**: 서베이는 기존 방법론의 장단점을 정리하는 참고 자료로 유용.

1. **사고 탐지 기법 선정**: Vision-TAD의 여러 패러다임 중 데이터 가용성에 맞는 방법 선택
   - 라벨 충분 → 3D CNN
   - 라벨 부족 → 약지도/비지도
2. **시간축 모델링**: TAA의 LSTM/GNN 기법을 응용해 사고 전 행위 순서 재구성
3. **불확실성 정량화**: Epistemic uncertainty로 판단 신뢰도 평가
4. **OOD 대응**: 한국 도로 환경이 학습 데이터와 다를 경우의 성능 저하 예측 및 대응

**한계**: 서베이 자체는 과실비율 예측의 고수준 방법론을 제시하지 않음 (기초 기술만 리뷰)
