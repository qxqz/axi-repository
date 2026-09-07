# iFinder: Structured Zero-Shot Vision-Based LLM Grounding for Dash-Cam Video Reasoning

- **arXiv ID:** 2509.19552v1
- **연도:** 2025
- **1저자:** Manyi Yao (NEC Laboratories America / UC Riverside / UC San Diego)
- **카테고리:** cs.CV, cs.AI

## 사용 데이터셋

| 항목 | 내용 |
|---|---|
| **이름** | 4가지 벤치마크 조합 |
| **규모** | MM-AU (1,953사고), SUTD-TrafficQA (4,111+6,075질문), LingoQA (100+500), Nexar Dashcam (100) |
| **특징** | Zero-shot 평가만 수행 (파인튜닝 X) |
| **평가** | 사고 원인 다지선다 + 개방형 질문 + 속성 추론 |

---

## 핵심 방법론: iFinder (8단계 파이프라인, 완전 학습 무관)

**1단계: 렌즈 왜곡 보정**
- GeoCalib + OpenCV
- 광각 렌즈 왜곡으로 인한 거리 오류 보정

**2단계: 장면 이해**
- InternVL (이미지 인코더): 날씨, 도로 타입, 일반 캡션
- VideoLLaMA2 (비디오 인코더): 시간축 문맥

**3단계: 자차 상태 추정**
- DROID-SLAM: Visual SLAM으로 카메라 포즈 계산
- 회전 각도, 정지 여부 판정

**4단계: 2D 객체 검출·추적**
- OWL-V2 (Open-Vocabulary 객체 검출)
- ByteTracker (다중 객체 추적)
- 각 객체에 고유 ID 부여

**5단계: 차로선 위치**
- OMR (Object/Lane Markup Recognition)
- 객체의 상대 차로 위치(좌/중앙/우)

**6단계: 거리 추정**
- Metric3D (단안 깊이 추정)
- SAM (분할)으로 객체 픽셀 범위 → 3D 거리 변환

**7단계: 객체 속성**
- InternVL로 색상, 크기 등 속성 추출

**8단계: 3D 방향**
- CenterTrack로 yaw(수평 회전각) 추정

### JSON 구조화 + 3블록 프롬프트

모든 정보를 **계층적 JSON**으로 조직화:
```json
{
  "scene": {"weather": "rain", "location": "intersection"},
  "objects": [
    {"id": 1, "type": "car", "color": "red", "lane": "center", "distance": 15m, "yaw": 90},
    ...
  ],
  "ego": {"action": "turning", "yaw": 45}
}
```

**3블록 프롬프트**:
1. **Key Explanation**: 최근 사고 원인을 명시
2. **Step Instructions**: 단계별 추론 과정 요구
3. **Peer V-VLM Response**: VideoLLaMA2의 초기 응답을 가설로 포함 (GPT-4o-mini가 수정/보완)

---

## Experiment에서 시도한 다른 방법들

### MLLM 에이전트 비교

| 모델 | MM-AU | SUTD-TrafficQA |
|---|---|---|
| VideoLLaMA2 | 52.89% | - |
| VideoChat2 | 49.56% | 42.17% |
| Video-LLaVA | 43.63% | 38.35% |
| DriveMM (AD 특화) | 24.22% | 43.90% |
| **iFinder (제안)** | **63.39%** | **50.93%** |

**성능 향상**: 순수 MLLM 대비 **10~16%p 우위**

### Ablation Study (각 모듈 제거 시)

| 제거 항목 | MM-AU 정확도 변화 | 영향도 |
|---|---|---|
| 객체 방향 (3D Yaw) | 63.39% → 58.83% | **-4.56%p** (최대) |
| 장면 이해 | → 57.81% | -5.58%p |
| 객체 속성 | → 59.04% | -4.35%p |
| Key Explanation | → 58.73% | -4.66%p |
| 거리 추정 | → 60.62% | -2.77%p (상대적 최소) |

**중요도 순서**: 방향(Yaw) > 장면 > 속성 > 설명 > 거리

### 주야간/악천후 성능

| 조건 | 정확도 | 분석 |
|---|---|---|
| 주간 맑음 | 71.23% | 기준 조건 |
| 야간 | 61.45% | -9.78%p (조명 감소) |
| 악천후 (비, 눈, 안개) | 61.89% | -9.34%p (인지 방해) |
| **모든 조건 평균** | **63.39%** | **일관된 강건성** |

**중요 발견**: End-to-end MLLM은 야간/악천후에 급격히 성능 저하, 하지만 iFinder는 구조화 표현으로 안정적

---

## 강점

- **완전 Training-free, Zero-shot**: 어떤 파인튜닝도 불필요
- **구조화 정보의 힘**: End-to-end MLLM 대비 **39%p 우위** (24% → 63%)
- **모든 기상/조명 조건에서 SOTA**: 악천후 견고성 입증
- **6가지 추론 카테고리 모두 최고 성능**: 
  - 객체 관계(Relation)
  - 속성(Property)
  - 인과(Causal)
  - 반사실(Counterfactual)
  - 행위(Action)
  - 책임(Attribution) ← **과실비율과 직결**
- **플러그인 구조**: 각 모듈(깊이, 방향, 추적) 교체 가능

---

## 한계점

- **계산 시간**: 다수 모듈 직렬 처리로 영상당 수백 초 소요 (실시간 불가)
- **비가시적 요소**: 의도, 도덕적 규범, 양보 행동 등 추론 불가
- **경계 케이스**: 물리적 충돌이 미미한 경우(near-miss vs collision) 판단 어려움
- **의존성**: 각 모듈의 오류가 누적 (특히 추적 오류 전파)
- **단안 카메라 한정**: 스테레오/LiDAR 없이 깊이 부정확성 내재

---

## 과실비율 프로젝트 적용 가능성

**매우 높음**: 이 논문이 가장 직접 적용 가능한 접근법.

1. **책임 귀속 (Attribution)**: 
   - "누가" 위험 행동을 했는가 (객체 ID + 행동)
   - "무엇을" 위반했는가 (신호, 차로, 속도)
   - "언제" 했는가 (프레임 기반 시간)

2. **구조화된 근거 제시**: 
   - 3D 거리/방향으로 시각적 오류 배제
   - JSON 형식으로 기계 판독·검증 가능

3. **야간 사고 처리**: 현재 MLLM이 약한 영역을 iFinder가 보완

4. **법정 제출용**: 
   - Step-by-step 추론 과정 명시
   - 각 모듈의 출력 투명하게 공개
   - "AI가 이러한 이유로 A 차량이 과실"이라는 설명 가능

5. **다중 각도**: 만약 여러 카메라 있다면 각각 독립 분석 후 일치성 검증

**제약**: 실시간 처리 불가능하므로 사후 분석(post-hoc)만 가능
