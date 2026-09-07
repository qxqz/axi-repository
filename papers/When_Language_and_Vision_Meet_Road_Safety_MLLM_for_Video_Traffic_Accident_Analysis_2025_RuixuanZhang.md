# When Language and Vision Meet Road Safety: Leveraging Multimodal Large Language Models for Video-Based Traffic Accident Analysis

- **arXiv ID:** 2501.10604v1
- **연도:** 2025
- **1저자:** Ruixuan Zhang (New York University)
- **카테고리:** cs.CV, cs.AI, cs.CL

## 사용 데이터셋

| 항목 | 내용 |
|---|---|
| **이름** | Toyota Woven Traffic Safety (WTS) Dataset |
| **규모** | 교차로 사고 영상 (테스트셋 기준: near-miss 39건, collision 106건, normal 104건) |
| **출처** | Toyota 교통 안전 연구 |
| **특징** | 오버헤드 감시카메라(overhead) + 차량 내 대시캠(egocentric) 양쪽 촬영 |
| **클래스** | 3가지: Collision (충돌), Near-miss (근접 회피), Normal (정상 주행) |
| **라벨** | 영상별 심각도 레이블 + 객체 경계 박스 |

---

## 핵심 방법론: SeeUnsafe 프레임워크

### 4단계 파이프라인

**1단계: Severity-based Aggregation**
- 장시간 영상을 짧은 클립으로 분할 (temporal segmentation)
- 각 클립별 심각도 레이블(0~1) 할당
- 영상 전체의 최고 심각도 → 영상 수준 클래스 결정 (집계 전략)

**2단계: Multimodal Prompt 설계**
- **텍스트 프롬프트**: 분류 기준 명시 (충돌의 정의, near-miss의 조건 등)
- **시각적 프롬프트**: Grounding DINO + SAM으로 검출·추적한 객체에 ID 레이블 오버레이
- MLLM에 구조화 응답 요청 (각 필드):
  - Video Class (충돌/근접회피/정상)
  - Object Description (등장 객체 목록)
  - Scene Context (교차로 형상, 신호 상태 등)
  - Justification (판단 근거)

**3단계: Visual Grounding (객체 추적)**
- Grounding DINO: 텍스트 기반 약약 감지 (text-based weak detection)
- SAM (Segment Anything Model): 정확 분할
- ByteTrack: 비디오 전체 객체 ID 일관성 유지
- 각 객체에 숫자 ID 부여 후 바운딩 박스 오버레이

**4단계: MLLM 에이전트 실행**
- GPT-4o, GPT-4o mini, LLaVA-NeXT 등 다양한 MLLM 평가
- 프롬프트 + 시각적 근거 이미지 입력
- 구조화 JSON 출력 해석

### IMS: Information Matching Score (신규 평가 메트릭)

기존 BLEU/ROUGE-L 대신 교통 안전 특화 지표:
- **Scene Context Matching**: 예측 교차로 형상과 실제 비교
- **Object Description Matching**: 검출 객체의 정확도 평가
- **Justification Matching**: 판단 근거의 논리성 평가
- GPT-4o로 속성별 점수 계산 후 평균

---

## Experiment에서 시도한 다른 방법들

### MLLM 에이전트 비교

| MLLM | 파라미터 | 분류 정확도 | 사진 설명 F1 |
|---|---|---|---|
| GPT-4o (최고) | 1700B | **76.71%** | 0.782 |
| GPT-4o mini | 8B | 71.27% | 0.756 |
| LLaVA-NeXT_interleave | 13B | 65.68% | 0.648 |
| LLaVA-NeXT_video | 13B | 63.15% | 0.621 |

### Visual Grounding 비교

| 설정 | 추적 성공률 | 설명 |
|---|---|---|
| Grounding DINO + SAM + ByteTrack | 51.47% | 올바른 객체 추적 (88/2K 영상) |
| Grounding 미적용 | - | baseline 대비 성능 저하 |

### 주야간 조건별 성능

| 시간대 | 영상 수 | 정확도 |
|---|---|---|
| 주간(daytime) | 19개 | 79% |
| 야간(nighttime) | 19개 | 68% |

### 카메라 뷰 일치성

| 비교 | 결과 |
|---|---|
| 오버헤드 vs 대시캠 | 대시캠이 일부 상황에서 occlusion 문제 |
| 단일 뷰 vs 다중 뷰 | 다중 뷰 보완 필요성 확인 |

---

## 강점

- **학습 불필요**: Zero-shot으로 기성 MLLM만으로 동작
- **확장성**: 교통 카메라 → 대시캠으로 도메인 확장 적용 가능
- **속성별 검색 지원**: 구조화 출력(Scene/Object/Justification)으로 세부 조회 가능
- **신규 메트릭**: IMS로 교통 안전 맥락에 맞는 평가 가능
- **근거 제시**: Visual Grounding으로 시각적 증거 제공 가능

---

## 한계점

- **혼동 케이스**: Near-miss와 Collision이 자주 혼동됨 (단안 카메라 부분 관찰 문제)
- **Grounding 의존성**: 검출·추적 모델의 품질에 직접 영향
- **클립 분할 방식**: 균등 분할 대신 키프레임 선택으로 개선 필요
- **MLLM 비용**: 추론 비용 높아 실시간·저자원 환경 부적합
- **야간 성능 저하**: 주간 79% vs 야간 68% (11%p 차이)

---

## 과실비율 프로젝트 적용 가능성

**높음**: MLLM 기반 시각적 근거 제시 능력이 법적 판단에 유용.

1. **구조화 질의응답**: "충돌 관여 차량은?" → 객체 ID 응답 → 과실 대상 특정
2. **장면 문맥 이해**: 신호등 상태, 교차로 형상 등을 Scene Context로 추출
3. **근거 제시**: Justification으로 판단 근거를 자연어로 설명
4. **다중 카메라 보완**: 오버헤드(객관적 위치) + 대시캠(주관적 시야) 결합
5. **신뢰도 평가**: IMS 점수로 판단 신뢰도 정량화 가능

**제약**: 현재 MLLM의 인과추론 능력은 제한적 (논문에서도 near-miss/collision 혼동 언급)
