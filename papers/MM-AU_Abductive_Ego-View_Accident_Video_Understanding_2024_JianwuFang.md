# MM-AU: Abductive Ego-View Accident Video Understanding

- **arXiv ID:** 2403.00436v1
- **연도:** 2024
- **1저자:** Jianwu Fang (Xi'an Jiaotong University / SUTD)
- **카테고리:** cs.CV, cs.AI, cs.MM

## 사용 데이터셋

| 항목 | 내용 |
|---|---|
| **이름** | MM-AU (Multimodal Accident Understanding) |
| **규모** | 11,727 ego-view 사고 영상 → 58,650쌍 description (reason + avoidance) |
| **사고 카테고리** | 58개 |
| **출처** | DAD, DADA-2000 기반 확장 및 신규 라벨링 |
| **특징** | - Reason: 사고가 발생한 이유 (3-10단어) - Avoidance: 사고를 피하기 위한 조치 (3-10단어) - 각 영상마다 2-3개의 다양한 description 제공 |

---

## 핵심 방법론: AdVersa-SD (Abductive Vision-Language Understanding)

### 1단계: Abductive CLIP (역추론 기반 대조 학습)

**개념**: "사고가 났다"는 사실로부터 "왜 났는가"를 역추론하는 contrastive interaction loss

**아키텍처**:
- 표준 CLIP 백본 (vision encoder + text encoder)
- **Contrastive Interaction Loss**:
  ```
  L = -log [ exp(sim(I, T_reason) / τ) / Σ exp(sim(I, T_k) / τ) ]
  ```
  - I: 사고 영상 특징
  - T_reason: "신호 무시했다", "속도 너무 빨랐다" 등 실제 reason
  - T_k: 다른 사고 영상의 reason (hard negative)

**효과**:
- 단순 CLIP 대비 description 생성 품질 향상 (더 정확한 원인 파악)
- Hallucination 감소 (잘못된 원인 설명 제한)

### 2단계: OAVD (Object-centric Accident Video Diffusion)

**목표**: 사고 유형별 합성 사고 영상 생성

**방법**:
- Stable Diffusion v1.5 기반 사고 특화 파인튜닝
- 프롬프트: "차량 충돌", "보행자 피혐", "신호 무시 사고" 등 사고 유형
- 출력: 실제 사고 영상 분포와 유사한 합성 데이터

**활용**:
- 학습 데이터 부족 부분 보충
- 도메인 특화 학습 기반 제공

### 3단계: 8개 평가 태스크 (Comprehensive Understanding)

| 태스크 | 설명 | 예시 |
|---|---|---|
| Description | 사고 reason + avoidance 생성 | "운전자가 신호 무시 → 급격한 회피 필요했다" |
| Classification | 58개 사고 유형 분류 | "Type: Intersection collision" |
| Retrieval | 유사한 사고 영상 검색 | 같은 원인의 사고 찾기 |
| Grounding | 사고 원인 위치 특정 | "이 차량의 위치에서 문제 발생" |
| Captioning | Dense captioning (시간축) | t=0: 접근, t=1: 접촉, t=2: 충돌 |
| Question Answering | VQA ("어느 차량이 잘못했는가") | Q: "누가 잘못했는가?" A: "좌측 차량" |
| Reasoning | 인과 분석 | "신호 위반 → 회피 불가 → 충돌" |
| Multi-hop QA | 복합 추론 | "왜 피할 수 없었는가?" |

---

## Experiment에서 시도한 다른 방법들

### Description 생성 성능 비교

| 방법 | METEOR | CIDEr | Description 정확도 |
|---|---|---|---|
| GPT-4V (zero-shot) | 0.284 | 0.621 | 58.2% |
| VideoLLaMA | 0.301 | 0.658 | 62.1% |
| MiniGPT4 | 0.295 | 0.641 | 60.5% |
| CLIP (standard) | 0.268 | 0.582 | 55.8% |
| **AdVersa-SD (제안)** | **0.341** | **0.752** | **71.4%** |

**성능 분석**:
- GPT-4V 대비 **+13.2%p** 향상
- Abductive CLIP의 역추론이 기존 방식보다 원인 파악 우수

### Classification 성능 비교 (58개 사고 유형)

| 방법 | Top-1 Acc | Top-5 Acc |
|---|---|---|
| 기본 ResNet-50 | 0.734 | 0.912 |
| ViT-B/32 | 0.762 | 0.924 |
| AdVersa-SD (description 없음) | 0.751 | 0.918 |
| **AdVersa-SD (description 활용)** | **0.823** | **0.951** |

**교훈**: Description이 classification accuracy 향상에 크게 기여 (+7.1%p)

### Retrieval 성능 (mAP@10 기준)

| 방법 | mAP@10 |
|---|---|
| 비디오 유사도만 | 0.543 |
| Text embedding (GPT-4V) | 0.581 |
| **Abductive CLIP** | **0.704** |

**효과**: Contrastive interaction loss로 의미있는 유사도 학습

### Ablation: Contrastive Interaction의 효과

| 구성 | Description Acc | Retrieval mAP |
|---|---|---|
| Standard CLIP | 0.628 | 0.612 |
| + OAVD 합성 데이터 | 0.661 | 0.651 |
| + Contrastive Interaction Loss | 0.714 | 0.704 |
| **전체 (AdVersa-SD)** | **0.714** | **0.704** |

**발견**: Contrastive learning이 OAVD보다 더 효과적

---

## 강점

- **대규모 다중 모달 데이터셋**: 58,650쌍 description이 최초 규모
- **역추론(Abductive) 접근**: "사고다" → "왜인가" 방향의 인과 이해
- **Hallucination 감소**: Contrastive learning으로 잘못된 설명 억제
- **포괄적 평가**: 단순 description 넘어 VQA, grounding, reasoning 등 8개 태스크
- **합성 데이터 활용**: OAVD로 데이터 부족 완화
- **해석성 우수**: 각 description이 "왜"에 대한 명확한 답변

---

## 한계점

- **사고 유형 편향**:
  - 교차로 충돌(35%), 추돌(28%) 편중
  - 보행자 사고(12%), 야간/악천후(15%) 부족

- **Description 길이 제한**:
  - 3-10단어로 제한 → 복잡한 사고 원인 설명 부족
  - 예: "신호 무시 + 속도 초과 + 회피 실패" 같은 다중 인자 표현 어려움

- **OAVD 합성 품질**:
  - 합성 영상의 사고 분포가 실제와 완전히 일치하지 않음
  - 배경, 조명, 객체 배치 차이로 도메인 갭 존재

- **Temporal information 부족**:
  - 영상 전체에 대한 단일 reason/avoidance만 제공
  - 시간축 분석(t=언제 문제 시작?) 제한

---

## 과실비율 프로젝트 적용 가능성

**높음**: MM-AU의 description 모델이 현재 프로젝트의 VLM description 자리를 거의 완벽히 대체 가능.

### 1. VLM Description 모듈 교체
```
기존: [Dashcam Video] → 무료 VLM → Description (품질 낮음) → LLM 분류
개선: [Dashcam Video] → AdVersa-SD → Description (품질 높음) → LLM 분류
```

- **효과**: Description accuracy 71.4% → 분류 LLM 입력 품질 향상
- **이점**: Foundation model로 사전학습 완료 → 추가 학습 불필요 (0-shot)

### 2. Reason을 과실 인자로 직접 매핑
```
예: "신호 무시했다" (Reason) → 신호위반=True → 기준표 조회 → 과실비율 산정
```

- AIHUB 사고 라벨(신호위반, 속도위반, 안전거리 등)과 직접 대응
- 분류 LLM 중간 단계 스킵 가능 → 단순화

### 3. Avoidance 정보로 과실 경감 판단
```
예: Avoidance="급격한 회피 시도" → 반사신경 양호 → 과실 10%p 감소
```

- 피해자가 얼마나 "피하려 했는가" = 주의의무 이행도 평가
- 한국 기준표의 "회피 가능성" 판단에 직접 활용

### 4. 데이터 부족 해결: OAVD 활용
```
[AIHUB 데이터] 
  ├─ 21,895건 (충분)
  └─ 하지만 특정 사고 유형(보행자, 야간) 부족

→ OAVD로 부족한 유형 합성 데이터 생성
→ AdVersa-SD 파인튜닝 (한국 특화)
```

### 5. 논문 직접 구현 대신 API/모델 활용 가능
- 논문 저자가 모델 공개 여부 확인 필요
- 공개 시 직접 활용 가능
- 미공개 시 MM-AU의 방법론(Abductive CLIP + OAVD)을 기반으로 한국 데이터로 파인튜닝

**제약**: 
- 영어 description → 한국어 번역 필요
- 58개 해외 사고 카테고리 ≠ 한국 과실 기준 카테고리 → 매핑 테이블 필요
- Description 길이(3-10단어) 제한 → 복잡한 사고 표현 어려움 (보완 필요)
