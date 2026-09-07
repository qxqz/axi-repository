# VRU-Accident: A Vision-Language Benchmark for Video Question Answering and Dense Captioning for Accident Scene Understanding

- **arXiv ID:** 2507.09815v1
- **연도:** 2025
- **1저자:** Younggun Kim (University of Central Florida)
- **카테고리:** cs.CV, cs.AI

## 사용 데이터셋

| 항목 | 내용 |
|---|---|
| **이름** | VRU-Accident (신규 벤치마크) |
| **규모** | 1,000개 실제 대시캠 영상 (보행자 730, 자전거 270) |
| **출처** | 실제 블랙박스 영상 |
| **라벨** | 6K VQA 쌍 (24K 선택지, 3.4K 고유 정답) + 1K 밀집 장면 설명 |
| **질문 카테고리** | 6가지: Weather & Light, Traffic Environment, Road Configuration, **Accident Type**, **Accident Cause**, **Prevention Measure** |

---

## 핵심 방법론

### 반자동 벤치마크 구축 파이프라인

**1단계: 영상 수집**
- 웹에서 실제 대시캠 사고 영상 수집
- VRU(보행자/자전거) 관여 사고만 선별

**2단계: 전문가 주석**
- 인간 주석자(교통 안전 전문가): 정답 부여
- 각 카테고리별 다지선다 질문 생성
- 밀집 장면 설명 (Dense Caption) 작성

**3단계: Counterfactual 오답 자동 생성**
- LLM 기반: 정답을 변경한 그럴듯한 오답 3개 자동 생성
- 인간 검증: 생성된 오답의 적절성 확인
- 최종: 4지선다형 문제 완성

### 평가 지표

- **VQA**: Accuracy (다지선다)
- **Dense Captioning**: SPICE, METEOR, COMET, ROUGE

---

## Experiment에서 시도한 다른 방법들

### 17개 MLLM 벤치마킹

| MLLM | 파라미터 | MM-AU | VRU-Accident |
|---|---|---|---|
| Gemini 1.5-flash | ? | - | **66.9%** |
| LLaVA-Video (7B) | 7B | - | 64.4% |
| Qwen2-VL (3B) | 3B | - | 51.2% |
| InternVL2.5 (1B) | 1B | - | 49.0% |
| Qwen2.5-VL | - | - | 48.8% |
| ... (13개 추가) | | | |
| **인간 전문가** | - | - | **94.7%** |

**성능 격차**: 최고 MLLM(66.9%) vs 인간(94.7%) = **27.8%p**

### 카테고리별 성능 분석

| 카테고리 | 최고 MLLM | 관찰 |
|---|---|---|
| Weather & Light | 87.5% | 상대적 용이 |
| Traffic Environment | 82.3% | 용이 |
| Road Configuration | 71.2% | 중간 |
| Accident Type | 68.4% | 어려움 |
| **Accident Cause** | **28.7%** | **극도로 어려움** ← |
| **Prevention Measure** | **40~62%** | **매우 어려움** ← |

**중요 발견**: MLLM은 "무엇인가" (객체, 환경)는 잘 판단하나, "왜인가"(원인), "어떻게인가"(예방)는 심각하게 약함

### Dense Captioning 비교

| 모델 | COMET | METEOR |
|---|---|---|
| Qwen2-VL (7B) | **0.721** | 0.312 |
| LLaVA-Video | 0.668 | 0.289 |
| GPT-4o | 0.651 | 0.303 |

---

## 강점

- **최초 VRU 벤치마크**: 보행자·자전거 특화 첫 VQA 데이터셋
- **6개 카테고리 설계**: 단순 객체 인식부터 원인·예방까지 포괄적 평가
- **정량적 한계 명시**: 현 MLLM이 인과 추론에 극도로 약함을 수치로 입증
- **반자동 구축**: LLM 기반 오답 생성으로 구축 비용 감소
- **실제 대시캠 데이터**: 현실성 높음

---

## 한계점

- **규모 제한**: 1,000개 영상은 대규모 벤치마크 대비 작음
- **Zero-shot만 평가**: 파인튜닝 성능 미측정
- **카테고리 불균형**: Weather(87.5%) vs Accident Cause(28.7%)로 성능 격차 극심
- **주관성**: "예방조치"는 여러 정답이 가능하나 평가 어려움
- **보행자/자전거 한정**: 차대차 사고 미포함

---

## 과실비율 프로젝트 적용 가능성

**높음**: 특히 "Accident Cause"와 "Prevention Measure" 카테고리가 과실 분석과 직결.

1. **원인 분류 체계 (Accident Cause)**:
   - VQA 형식으로 "누가" + "어떤 행위"를 구조화
   - 예: "운전자 A가 신호를 위반했는가?" → Yes/No/파악 불가

2. **VQA 기반 과실 판단 프레임워크**:
   - 현재 MLLM이 약한 부분(원인 28.7%)이므로, 구조화된 질문으로 보완 필요
   - 예:
     - "신호등은 빨강인가?" (객체 인식 - MLLM 가능)
     - "A차가 신호를 위반했는가?" (인과 추론 - MLLM 약함 → 보조 모듈 필요)

3. **Prevention Measure로 주의의무 재평가**:
   - "B차가 할 수 있었던 행동" vs "실제 행동" 비교
   - 회피 가능성이 있었다면 B의 과실비율 상향

4. **벤치마크 확장**:
   - 이 논문의 6개 카테고리를 과실 특화 버전으로 커스터마이징
   - 예: "신호 위반 여부", "우선권 침해 여부", "안전거리 미확보" 등

**제약**: MLLM 성능이 부족하므로, VQA 결과만으로는 신뢰도 낮음 → 추가 검증 필요
