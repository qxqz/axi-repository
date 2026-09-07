# 14개 arXiv 논문 정리 완료

## 작성 완료 논문 목록 (총 14개)

### 1. AccidentGPT (2401.03040)
**파일**: `AccidentGPT_Large_Multi-Modal_Foundation_Model_for_Traffic_Accident_Analysis_2024_KebinWu.md`
- **특징**: 개념 논문 (실험 미포함)
- **핵심**: 멀티모달 파운데이션 모델 비전 제시

### 2. TSGi (2407.05910)
**파일**: `Enhancing_Vision-Language_Models_with_Scene_Graphs_for_Traffic_Accident_Understanding_2024_AaronLohner.md`
- **특징**: 씬 그래프 + CLIP 통합, 실제 구현
- **성능**: Balanced accuracy 57.77%
- **장점**: 공간 관계 구조화

### 3. SeeUnsafe (2501.10604)
**파일**: `When_Language_and_Vision_Meet_Road_Safety_MLLM_for_Video_Traffic_Accident_Analysis_2025_RuixuanZhang.md`
- **특징**: MLLM 기반, Zero-shot
- **성능**: 분류 정확도 76.71%
- **장점**: Visual Grounding으로 근거 제시

### 4. SafePLUG (2508.06763)
**파일**: `SafePLUG_Pixel-Level_MLLM_for_Traffic_Accident_Understanding_2025_ZihaoSheng.md`
- **특징**: 픽셀 수준 segmentation + 시간 국소화
- **성능**: 7B 모델로 72B 능가
- **장점**: 정확한 손상 부위 지정

### 5. Vision-TAD/TAA Survey (2308.15985)
**파일**: `Vision-Based_Traffic_Accident_Detection_and_Anticipation_Survey_2023_JianwuFang.md`
- **특징**: 31개 벤치마크 리뷰
- **내용**: TAD/TAA 방법론 분류 체계

### 6. SlowFast (2412.03903)
**파일**: `SlowFast_Networks_for_Near-Miss_Incident_Analysis_in_Dashcam_Videos_2024_YuchengZhang.md`
- **특징**: 인간 뇌 시각 인지 모방
- **핵심**: Slow/Fast pathway 이중 스트림

### 7. AVD2 (2502.14801)
**파일**: `AVD2_Accident_Video_Diffusion_for_Accident_Video_Description_2025_ChengLi.md`
- **특징**: Diffusion 기반 데이터 증강
- **성능**: Description 90.12%, Avoidance 72.18%
- **장점**: 합성 비디오로 학습 데이터 확충

### 8. iFinder (2509.19552) ⭐ **가장 실용적**
**파일**: `iFinder_Structured_Zero-Shot_VLM_Grounding_for_Dashcam_Video_Reasoning_2025_ManyiYao.md`
- **특징**: 완전 Training-free, 구조화 JSON 출력
- **성능**: MM-AU 63.39%, SUTD 50.93%
- **장점**: 책임 귀속 최고 성능, 악천후 견고

### 9. CST-S3D (2301.02726)
**파일**: `CST-S3D_Augmenting_Ego-Vehicle_for_Traffic_Near-Miss_and_Accident_Classification_2023_HilmilPradana.md`
- **특징**: 도메인 이동(day↔night), Near-miss 분류
- **성능**: 74.45% (재어노테이션 후)
- **장점**: 라벨 품질 개선 중요성 입증

### 10. VRU-Accident (2507.09815) ⭐ **과실 설계 참고**
**파일**: `VRU-Accident_Vision-Language_Benchmark_for_VQA_and_Dense_Captioning_2025_YounggunKim.md`
- **특징**: 6-category VQA (Weather, Environment, Type, **Cause**, **Prevention**, Configuration)
- **성능**: 최고 MLLM 66.9% vs 인간 94.7%
- **문제점**: Cause 28.7% (극도로 어려움) ← 과실 판단의 핵심 갭

### 11. TRIVIA (2307.09636)
**파일**: `TRIVIA_Traffic-Domain_Video_Question_Answering_with_Automatic_Captioning_2023_EhsanQasemi.md`
- **특징**: 지식 그래프 + 자동 캡션 생성
- **성능**: 32.7% → 39.2% (+6.5%p)
- **한계**: 정지형 카메라 전용

### 12. DeepAccident (2304.01168)
**파일**: `DeepAccident_Motion_and_Accident_Prediction_Benchmark_for_V2X_Autonomous_Driving_2023_TianqiWang.md`
- **특징**: V2X (차-차-인프라) 협력, CARLA 시뮬
- **데이터**: 57K 프레임 (nuScenes 7배)
- **제약**: 인프라 의존, Sim2Real gap

### 13. AccNet (2409.01256)
**파일**: `AccNet_Real-time_Accident_Anticipation_via_Monocular_Depth-Enhanced_3D_Modeling_2024_HaichengLiao.md`
- **특징**: 단안 깊이 추정 + GNN
- **성능**: AP 0.725, mTTA 3.894초
- **장점**: 시각적 오판 해결, 실시간 가능

### 14. EQ-TAA (2506.10002)
**파일**: `EQ-TAA_Equivariant_Traffic_Accident_Anticipation_via_Diffusion-Based_Video_Synthesis_2025_JianwuFang.md`
- **특징**: 완전 비지도, Diffusion 기반 인과 추론
- **성능**: AP 0.725 (지도학습 Cog-TAA 0.744에 근접)
- **장점**: 라벨 불필요, 배경 혼동 제거

---

## 파일 확인

모든 14개 파일은 `C:\Users\qxqz3\workspaces\AccidentAnalysis\papers\` 디렉토리에 저장됨.

각 파일 구조:
- 기본 정보 (arXiv ID, 연도, 저자)
- 사용 데이터셋
- 핵심 방법론
- Experiment에서 시도한 다른 방법들
- 강점 & 한계점
- 과실비율 프로젝트 적용 가능성

---

## 프로젝트 설계 핵심 인사이트

### 🎯 추천 방법론 조합 (Phase 1-3)

**Phase 1: 객체 검출 + 관계 모델링**
- TSGi의 씬 그래프 + iFinder의 구조화 표현
- 결과: 차량 간 거리, 방향, 차로 관계 객관화

**Phase 2: 인과 추론**
- VRU-Accident의 VQA 프레임 (6-category)
- TRIVIA의 지식 그래프 개념
- SafePLUG의 픽셀 수준 근거
- 결과: "무엇이 충돌했는가" + "왜 충돌했는가" 동시 판단

**Phase 3: 과실비율 정량화**
- AccNet의 시간축 분석 (mTTA)
- iFinder의 책임 귀속 (Attribution)
- CST-S3D의 사고 유형 분류 체계
- 결과: "누가", "어디서", "언제" 기반 과실비율 산정

### ⚠️ VLM 단독 접근의 한계

| 논문 | 최고 성능 | 한계 |
|---|---|---|
| SeeUnsafe (MLLM) | 76.71% | near-miss/collision 혼동 |
| VRU-Accident (MLLM) | 66.9% | Cause 28.7% (극도로 약함) |
| iFinder (구조화) | **63.39%** | **MLLM보다 낮으나 견고성 우수** |

**교훈**: 순수 MLLM보다 구조화 정보 퓨전이 신뢰도 높음

### 📊 국내 과실 기준과 맵핑 필요

- CST-S3D 16개 사고 유형 → 대한교통안전공단 기준표
- VRU-Accident 6-category → 신호/속도/안전거리/차로 등 과실 인자
- iFinder Attribution → 법적 책임 할당 근거

### 💡 데이터 부족 해결책

- AVD2의 Diffusion 기반 합성 (사고 사건 부족)
- EQ-TAA의 비지도 학습 (라벨 부족)
- CST-S3D의 도메인 변환 (야간/악천후 부족)
