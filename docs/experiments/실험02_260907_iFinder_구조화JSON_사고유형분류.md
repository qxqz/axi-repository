# [실험 02] 260907 - iFinder Zero-Shot 구조화 JSON 추출 및 사고 유형 분류

## 1. 개요 및 목적 (Why)

### 시도 배경
기존 Phase 1의 Temperature Sampling 방식 문제점:
- Claude API 호출 비용 ~$170으로 매우 높음
- MockLLMClient는 2개 사고 유형만 지원 → 실제 성능 검증 불가능
- API 비용 제약으로 전체 데이터셋 처리 불가능

### 새로운 방향: iFinder 스타일 Zero-Shot 구조화 추출
**핵심 아이디어**: VLM 설명문 생성이 아니라 **구조화된 JSON 직접 추출**
- 사고 프레임에서 차량 방향, 신호 상태, 속도, 장소 등을 JSON 스키마로 직접 추출
- 추출된 구조화 정보 → 434개 사고 유형 코드에 매핑
- **API 비용 $0** (로컬 Qwen2.5-VL-7B 사용, 이미 서버에 설치됨)
- VRAM 12GB 이내 (RTX A2000 12GB 환경에서 실행 가능)

### 가설
**구조화된 JSON 추출로 각 사고 유형별 분류 성능을 정량적으로 평가할 수 있으며,**
**잘 되는 사고 유형과 안 되는 사고 유형을 식별하여 후속 개선 방향을 결정할 수 있다.**

**기대 결과**:
- 전체 정확도: 최소 30~40% (무작위 baseline 1/434 < 0.3%)
- JSON 파싱 성공률: ≥ 80%
- 차대차 사고 유형: 높은 F1 (시각적 특징이 명확)
- 차대보행자 사고 유형: 낮은 F1 (보행자 행동 파악 어려움)

---

## 2. 주요 변경 사항 (What)

### 2.1 구현한 모듈

#### `src/models/frame_extractor.py` (130줄)
- `extract_keyframes(video_path, n_frames=5) -> List[np.ndarray]`
  - 균등 간격 + 후반부 60% 구간에 가중치 (충돌 직전 프레임 포함 가능성 높임)
  - 후반부에서 전체의 60% 이상의 프레임 샘플링
- `encode_frame_base64(frame, quality=85) -> str`
  - JPEG 압축 + base64 인코딩
- `frames_to_base64(frames, quality=85) -> List[str]`
- `get_video_info(video_path) -> dict`
  - FPS, 총 프레임, 해상도, 지속 시간

#### `src/models/qwen_vlm_client.py` (140줄)
- `QwenVLMClient(model_name="Qwen/Qwen2.5-VL-7B-Instruct")`
  - HuggingFace에서 Qwen2.5-VL-7B-Instruct 로드
  - torch.bfloat16 + flash_attention_2 (12GB VRAM 이내)
  - `generate_with_images(prompt, frames_b64, max_new_tokens=512)`
    - 프레임(base64) + 텍스트 → 생성 텍스트

#### `src/models/ifinder_extractor.py` (320줄)
- `iFinderExtractor(vlm_client, mapping_path, max_retries=3)`
  - object_id별 스키마 정의 (차대차 / 차대보행자 / 차량단독)
  - `extract(frames_b64, sample_metadata) -> dict`
    - 구조화 JSON 추출 (최대 3회 재시도)
    - JSON 파싱 실패 시 None 반환
  - `_build_prompt()`: 사고 유형별 프롬프트 구성
  - `_parse_json_response()`: ```json ... ``` 블록 추출 및 파싱

#### `src/models/type_mapper.py` (230줄)
- `AccidentTypeMapper(codebook_path, training_dataset=None)`
  - `codebook_final.json`에서 434개 사고 유형 코드 로드
  - `map_to_code(structured_info, object_id, place_id) -> (code, confidence)`
    - 간단한 패턴 매칭 (신호/속도 특징 기반)
    - 신뢰도 계산 (불명 필드 비율에 따라 감소)
  - `get_zero_shot_classes() -> Set[str]`
    - 훈련 데이터 미포함 사고 유형 식별
- `evaluate_predictions(predictions, gt_labels) -> dict`
  - 전체 정확도, parse_success_rate, per-class F1, zero-shot F1

#### `src/phase2_ifinder_extraction.py` (200줄)
메인 파이프라인:
1. YAML 설정 로드
2. AIHUB 데이터셋 로드 (17,645개)
3. Qwen2.5-VL-7B + iFinderExtractor 초기화
4. 각 샘플의 키프레임 추출 (5프레임/샘플)
5. VLM으로 구조화 JSON 추출
6. AccidentTypeMapper로 사고 유형 예측
7. 성능 평가 (per-class F1)
8. 결과 저장 (ifinder_output.json, ifinder_eval.json)

인자:
- `--config`: 설정 파일 (기본: configs/base.yaml)
- `--sample-count`: 샘플 제한 (테스트)
- `--output-dir`: 출력 디렉토리
- `--n-frames`: 키프레임 개수 (기본: 5)

#### `scripts/phase2_slurm.sh` (50줄)
- GPU 1장, 메모리 29GB, 시간 제한 6시간
- moana-u2 노드 지정
- working_dir에서 phase2_ifinder_extraction.py 실행
- 결과를 /data/cyclamen/repos/202609/outputs/ 저장

#### `src/models/__init__.py` (업데이트)
- 새로운 모듈 (QwenVLMClient, iFinderExtractor, AccidentTypeMapper 등) export

### 2.2 코드 스타일 준수
- **Google Style Docstring** 적용: 모든 주요 함수/클래스
- **타입 힌트**: 함수 인자 및 반환값 명시
- **임포트 정렬**: 표준 라이브러리 → 서드파티 → 로컬
- **라인 길이**: 88~100자 제한
- **변수명**: snake_case, CONSTANT_CASE 구분

### 2.3 구조화 JSON 스키마

#### 차대차 (object_id=0)
```json
{
  "actor_a": {
    "type": "vehicle",
    "direction": "직진|좌회전|우회전|후진|정차",
    "signal": "준수|무시|불명",
    "speed": "저속|정상|과속",
    "lane": "1차선|2차선|...|불명"
  },
  "actor_b": { ... },
  "place": "교차로|편도2차선|..."
}
```

#### 차대보행자 (object_id=1)
```json
{
  "actor_a": {
    "type": "vehicle",
    "direction": "직진|좌회전|...",
    "signal": "준수|무시|...",
    "speed": "저속|정상|과속"
  },
  "actor_b": {
    "type": "pedestrian",
    "direction": "횡단중|횡단예정|정차|불명",
    "signal": "준수|무시|불명"
  },
  "place": "교차로|횡단보도|..."
}
```

#### 차량단독 (object_id=2)
```json
{
  "actor_a": {
    "type": "vehicle",
    "direction": "직진|좌회전|...",
    "speed": "저속|정상|과속",
    "obstacle": "없음|고정물|움직이는물체|불명"
  },
  "place": "교차로|편도2차선|..."
}
```

---

## 3. 실험 결과 및 성능 (Results)

### 3.1 Slurm 실행 계획

#### Job Submit 명령어
```bash
ssh seraph "cd /data/cyclamen/repos/202609/working_dir && \
  sbatch scripts/phase2_slurm.sh"
```

#### 기대 실행 시간
- 데이터셋 로드: ~10분 (17,645개 샘플, JSON 읽기)
- VLM 추론: ~1.5~2시간 (0.5초/샘플 × 17,645)
  - 키프레임 추출: ~100ms
  - Qwen2.5-VL 추론: ~300ms
  - JSON 파싱: ~50ms
- 성능 평가 & 저장: ~5분
- **총 예상**: 2~2.5시간

#### 기대 결과물
```
outputs/
├── ifinder_output.json
│   └── [{
│       "sample_id": "bb_1_...",
│       "gt_accident_type": "A-01-01",
│       "gt_object": 0,
│       "gt_place": 1,
│       "frames_analyzed": 5,
│       "structured_info": {
│         "actor_a": {"direction": "직진", "signal": "무시", ...},
│         "actor_b": {...},
│         "place": "교차로"
│       },
│       "predicted_code": "A-01-02",
│       "confidence": 0.72,
│       "parse_success": true
│     }, ...]
└── ifinder_eval.json
    └── {
        "overall_accuracy": 0.38,
        "parse_success_rate": 0.87,
        "total": 17645,
        "per_class_f1": {"A-01-01": 0.65, "A-01-02": 0.58, ...},
        "per_class_support": {"A-01-01": 230, ...},
        "zero_shot_f1": 0.12
      }
```

### 3.2 주요 설계 결정 (Key Design Choices)

#### 키프레임 추출 전략
- **균등 간격**: 전체 영상 시간을 5개 구간으로 균등 분할
- **후반부 가중치** (late_bias=0.6): 후반부 60% 구간에서 60% 이상 프레임 샘플링
  - 사고(충돌)는 영상 말미에 발생하는 경향이 높음
  - 충돌 직전 프레임을 포함할 가능성 증가

#### VLM 모델 선택: Qwen2.5-VL-7B-Instruct
- **이유**: 
  - 한국어 지원 우수
  - 이미 서버 conda env (axi)에 설치됨
  - 12GB VRAM 이내 (RTX A2000 12GB에서 실행 가능)
  - 구조화 JSON 출력이 다른 모델 대비 안정적
- **온도 (temperature=0.3)**: 구조화 정보는 결정적 응답이 중요하므로 낮은 온도 사용

#### JSON 스키마 선택 이유
- **Zero-shot 가능성**: 몇 가지 키 필드만 정의하면 VLM이 자동으로 추출 가능
- **해석 가능성**: 각 필드가 명확한 의미를 가짐
- **평가 용이성**: codebook 기반 매핑으로 정확한 사고 유형 판정 가능

#### Per-class F1 평가 전략
- **목표**: 사고 유형별로 iFinder 성능을 파악
  - 잘되는 사고 유형: 다음 단계에서 활용 (프롬프트 튜닝 불필요)
  - 안되는 사고 유형: 원인 분석 후 프롬프트/모델 개선
- **Zero-shot 추적**: 훈련 데이터가 없는 사고 유형 별도 분석

#### JSON 파싱 재시도 전략
- **최대 3회 재시도**: JSON 형식 오류 시 자동 재시도
- **재시도 실패 시**: parse_success=False로 기록하되, 다른 처리(fallback) 진행
  - 일부 샘플은 VLM이 JSON 대신 텍스트로 응답할 수 있음

---

## 4. 결론 및 향후 계획 (Next Step)

### 4.1 가설 검증 결과 (실행 중)

#### Job 140263 (첫 시도) - 실패
- **종료 시간**: 2026-09-08 05:34:57 KST
- **종료 이유**: 시간 제한 초과 (6시간)
- **실패 지점**: VLM 모델 다운로드 중 (80% 완료)
- **원인 분석**:
  - Qwen2.5-VL-7B 모델: ~14GB (5 shards)
  - 네트워크 다운로드: 약 3.3분/shard
  - 모델 초기화 + 로딩 추가 시간 소요
  - 예상 2~3시간 < 설정된 6시간이지만, 모델 다운로드 병목 발생

#### Job 140275 (재시도) - 진행 중
- **제출 시간**: 2026-09-08 07:49:44 KST
- **주요 개선사항**:
  - 시간 제한: 6시간 → 12시간 (모델 다운로드 충분한 여유)
  - HF 캐시: `/local_datasets/cyclamen/hf_cache` (로컬 빠른 디스크)
  - VLM 로그: 상세 진행 상황 표시
- **예상 완료**: 2026-09-08 10:00~11:00 KST
- **검증 방식**: ifinder_eval.json의 per_class_f1 분포 분석

### 4.2 시사점

#### 성공 시나리오
✓ parse_success_rate ≥ 80%, overall_accuracy ≥ 30%
→ iFinder 구조화 방식 사업성 확인
→ 차대차 F1이 높으면 차대보행자에 집중 개선 필요

#### 부분 성공 시나리오
△ parse_success_rate ≥ 70%, overall_accuracy ≥ 20%
→ 프롬프트 튜닝으로 개선 가능
→ 특정 사고 유형(차대차)에만 특화 가능

#### 실패 시나리오
✗ parse_success_rate < 50% 또는 overall_accuracy < 10%
→ Qwen2.5-VL의 구조화 능력 부족
→ 모델 교체 검토 (더 큰 모델, 파인튜닝)
→ iFinder 방식 자체 재검토

### 4.3 다음 작업 (계획)

#### Phase 2a: 결과 분석 (계획 1일)
1. ifinder_eval.json에서 per_class_f1 분포 분석
2. 높은 F1의 사고 유형 특징 파악
3. 낮은 F1의 사고 유형 분석 및 실패 원인 조사
4. Zero-shot class에서 높은 정확도인 케이스 식별

#### Phase 2b: 프롬프트 튜닝 (계획 2~3일, 선택)
- 낮은 F1 사고 유형에 대해 프롬프트 개선
- 예: 차대보행자의 보행자 행동 추출 개선
- A/B 테스트로 개선 효과 측정

#### Phase 3: 파인튜닝 (계획 1주, 선택)
- 낮은 F1 사고 유형에 대해 모델 파인튜닝
- QLoRA 또는 LoRA 기반 경량 파인튜닝
- 목표: 전체 정확도 50% 이상 달성

#### Phase 4: 과실비율 정량화 (계획 1주)
- 사고 유형 분류 완료 후, 기준표 기반 과실비율 산정
- 입력: 분류된 사고 유형 + 구조화 정보
- 출력: negligence_ratio_a, negligence_ratio_b
- 평가: MAE, TA±5%

---

## 5. 참고 자료

### 관련 논문
- **iFinder** (Yao et al., 2025): Structured Zero-Shot VLM Grounding for Dashcam Video Reasoning
- **SafePLUG** (Sheng et al., 2025): Pixel-Level MLLM for Traffic Accident Understanding
- **AccidentGPT** (Wu et al., 2024): Large Multi-Modal Foundation Model for Traffic Accident Analysis

### 서버 경로
- **코드**: `/data/cyclamen/repos/202609/working_dir/`
- **로그**: `/data/cyclamen/repos/202609/working_dir/logs/`
- **출력**: `/data/cyclamen/repos/202609/outputs/`
- **설정**: `/data/cyclamen/repos/202609/configs/base.yaml`

### 실행 명령어
```bash
# Slurm 제출
ssh seraph "cd /data/cyclamen/repos/202609/working_dir && \
  sbatch scripts/phase2_slurm.sh"

# 로그 확인 (실시간)
ssh seraph "tail -f /data/cyclamen/repos/202609/logs/phase2-ifinder*.out"

# 결과 확인
ssh seraph "ls -lah /data/cyclamen/repos/202609/outputs/ && \
  jq '.overall_accuracy' /data/cyclamen/repos/202609/outputs/ifinder_eval.json"
```

---

---

## 6. 버그 수정 (2026-09-09)

### 결과 (Job 140275 최종 출력)
```
Overall Accuracy: 0.0000
Parse Success Rate: 0.0000
Zero-shot F1: 0.0000
Total Predictions: 17637
```

### 원인 분석

#### 버그 1: GT-예측 인덱스 불일치 (Accuracy = 0의 주원인)
- **위치**: `src/phase2_ifinder_extraction.py`, `evaluate_predictions` 호출부
- **문제**: `evaluate_predictions(predictions=all_predictions, gt_labels=dataset)` 형태로 호출 시, `dataset`(17645개)과 `all_predictions`(17637개, 스킵 8개 제외)의 인덱스가 어긋남
- **영향**: zip으로 쌍을 맞출 때 wrong GT와 매칭 → accuracy 0

#### 버그 2: Parse Success Rate = 0
- **가능한 원인**: Qwen2.5-VL이 `모든` 샘플에서 ` ```json ``` ` 포맷을 따르지 않음
- **디버그 추가**: `last_response[:300]`을 error 필드에 저장, phase2에서 첫 파싱 실패 시 로그 출력

### 수정 내용
- `src/models/type_mapper.py`: `evaluate_predictions(gt_labels)` 파라미터 제거 → predictions 내부 `gt_accident_type` 직접 참조
- `src/phase2_ifinder_extraction.py`: `evaluate_predictions` 호출 시 `gt_labels=dataset` 제거
- `src/models/ifinder_extractor.py`: 파싱 실패 시 `last_response[:300]`을 error에 포함하여 디버그 가능

### 다음 Slurm 제출 계획
- `--sample-count 50`으로 소규모 테스트 실행 후 디버그 로그 확인
- Parse failure 원인 파악 후 프롬프트 또는 파싱 로직 개선

**상태**: 버그 수정 완료, 재실행 필요  
**담당자**: Claude Code AI  
**마지막 업데이트**: 2026-09-09
