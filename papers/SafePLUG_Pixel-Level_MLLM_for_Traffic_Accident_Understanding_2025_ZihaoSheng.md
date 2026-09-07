# SafePLUG: Empowering Multimodal LLMs with Pixel-Level Insight and Temporal Grounding for Traffic Accident Understanding

- **arXiv ID:** 2508.06763v3
- **연도:** 2025
- **1저자:** Zihao Sheng (University of Wisconsin-Madison)
- **카테고리:** cs.CV, cs.AI

## 사용 데이터셋

| 항목 | 내용 |
|---|---|
| **이름** | SafePLUG-Bench (신규 구축) |
| **규모** | 220K+ QA 쌍 |
| **출처** | DoTA + MM-AU 기반 |
| **특징** | 최초로 **픽셀 수준 QA**를 지원하는 교통사고 벤치마크 |
| **라벨 유형** | Bbox, Segmentation Mask, Temporal Grounding, Region QA, **Pixel-Level Grounding QA** |
| **평가 메트릭** | BLEU, CIDEr, SPICE, METEOR, mIoU(segmentation), Temporal Localization mIoU |

---

## 핵심 방법론

### SafePLUG 아키텍처 (7B 모델)

**백본**: Vicuna-7B v1.5 + LanguageBind 비디오/이미지 인코더 + CLIP-L/14 + SAM ViT-H

**4가지 핵심 컴포넌트**:

**1. Visual Prompt Encoder**
- 임의 형태의 마스크/폴리곤 ROI 입력 수용
- Masked average pooling으로 region-aware 특징 추출
- 공간적 근거 정보를 쿼리로 변환

**2. Number Prompt**
- 비디오 프레임에 숫자 인덱스(0, 1, 2, ..., T) 오버레이
- 모델 아키텍처 변경 없이 temporal grounding 능력 부여 (비용 효율적)
- "프레임 3에서 어디?"라는 질문에 시간축 국소화 가능

**3. SAM-based Pixel Decoder**
- LLM 어휘에 새 토큰 `<SEG>` 추가
- 숨겨진 상태 임베딩 → SAM decoder로 전달
- 픽셀 수준 세그멘테이션 마스크 생성 (바운딩박스 대신 정확한 폴리곤 추출)

**4. Dual-LoRA Training**
- **LoRA 1** (r=16): 언어 생성용 (Attention + FFN 전체)
- **LoRA 2** (r=8): 마스크 생성용 (FFN만)
- 두 브랜치 독립 훈련으로 다중 태스크 동시 최적화

### 5가지 QA 태스크

1. **Spatial QA**: "빨간 차 어디?"
2. **Temporal QA**: "프레임 2에 초록 신호?"
3. **Temporal Grounding QA**: "사고는 언제부터?"
4. **Pixel Grounding QA**: "차량 손상 부위?"(정확한 마스크)
5. **Region QA**: "이 구역에 몇 대?"(ROI 내 속성)

---

## Experiment에서 시도한 다른 방법들

### 대형 범용 모델과의 비교 (7B vs 72B~78B)

| 모델 | 파라미터 | Region QA BLEU | Pixel QA mIoU |
|---|---|---|---|
| Qwen2.5-VL | 72B | 19.89 | 단측정 불가 |
| InternVL3 | 78B | 18.45 | 단측정 불가 |
| **SafePLUG** | **7B** | **34.54** | **64.07** |
| LLaVA (7B) | 7B | 21.34 | 38.21 |

**중요 발견**: 소형 모델이 특화 설계로 대형 범용 모델 능가

### Ablation Study

**표: 컴포넌트별 영향도 (Mean Score 기준)**

| 구성 | Mean Score | 설명 |
|---|---|---|
| Frozen (기준) | 4.31 | 훈련 없음 |
| Frozen + LoRA (언어만) | 18.43 | 언어 생성만 |
| Frozen + Dual-LoRA | **43.02** | 언어+마스크 모두 훈련 |

**10배 향상** (4.31 → 43.02)

**표: 개별 구성 요소의 기여도**

| 제거 항목 | 지표 변화 | 영향도 |
|---|---|---|
| Number Prompt | Temporal Localization mIoU: 43.18 → 28.33 | **14.85%p** (높음) |
| Visual Prompt | Region QA BLEU: 34.54 → 18.75 | **15.79%p** (높음) |
| Pixel Decoder | Pixel Grounding mIoU: 64.07 → 20.46 | **43.61%p** (극히 높음) |
| SAM 백본 | Pixel Quality: 64.07 → 41.32 | **22.75%p** |

---

## 강점

- **소형 모델의 성능**: 7B로 72~78B 대형 모델 능가 (효율성)
- **다중 그래닝 지원**: 픽셀-영역-프레임 수준의 계층적 공간·시간 추론
- **정확한 객체 국소화**: 바운딩박스 → 정확 마스크로 과실 영역 특정 가능
- **비용 효율**: Number Prompt는 추가 계산 비용 거의 없음
- **픽셀 수준 근거**: 보험·법적 분쟁에서 손상 부위를 정밀하게 지정 가능

---

## 한계점

- **장거리 비디오 미지원**: 프레임 수 제약 (현재 수십 프레임만)
- **다중 모달리티 부재**: 오디오, 센서 데이터 미포함
- **실시간 배포 미검증**: 추론 속도, 메모리 효율성 미측정
- **일반화 평가 부족**: 교통사고 외 일반 시나리오에서의 성능 미확인
- **라벨 품질 의존**: SafePLUG-Bench의 주석 정확성이 모델 성능 한계를 결정

---

## 과실비율 프로젝트 적용 가능성

**높음**: 픽셀 수준 근거 제시가 법적 분석에 직접 유용.

1. **손상 부위 정확 특정**: Pixel Grounding으로 차량 손상 위치를 폴리곤으로 지정
   - 예: 앞범퍼 우측 손상 → "피고 차량이 우측 차로에서 진출"의 근거
2. **충돌점 재구성**: 다각도 영상의 손상 부위 마스크를 3D로 정렬 → 충돌 각도 추정
3. **신호등 상태 판정**: Pixel QA로 신호등 색상(빨강/초록)을 정확히 판정
4. **차로선 인식**: Temporal Number Prompt로 각 프레임의 차로선 위치 추적
5. **속도 추정 보조**: 물체 크기 변화를 프레임 수로 시간화 → 상대 속도 계산

**제약**: 현재는 객체 검출·분할에 집중, 인과 추론(어느 행위가 사고를 야기했는가)은 별도 필요
