# [실험33] 261119 - Phase 33: Qwen2.5-VL-7B 4bit VLM 텍스트 추출

## 1. 개요 및 목적 (Why)
- **시도 배경**: Phase 14~32까지 vision backbone(SlowFast, X-CLIP 등)으로 MAE 20 한계 도달. perception 병목 해결을 위해 VLM 텍스트 기반 접근으로 전환.
- **가설**: Qwen2.5-VL-7B 4bit 양자화로 A2000 12GB에서 실행 가능하며, TrafficRAG 방식(장면배경/참여자/행동시퀀스/과실단서 4필드)으로 사고 description을 추출하면 과실비율 reasoning의 입력 품질이 대폭 향상될 것.

## 2. 주요 변경 사항 (What)
- **모델**: Qwen2.5-VL-7B (4bit 양자화), 프레임 8장 샘플링
- **추출 대상**: Training 전체 17,641 샘플
- **스크립트**: `scripts/phase33_vlm_extract.sh` (resume 모드 지원)
- **v3 프롬프트**: 중국어 차단, 반복 방지, few-shot 포함

## 3. Job 제출 이력

| Job ID | 제출일시 | 상태 | 진행 | 비고 |
|--------|----------|------|------|------|
| 221740 | 11/19 | TIMEOUT | 5520/17641 (성공=5520, 실패=0) | 24h 초과 |
| 222502 | 11/21 | TIMEOUT | 11070/17641 (성공=5540, 실패=2) | 5528부터 resume, 24h 초과 |
| 222757 | 11/22 | TIMEOUT | 16590/17641 (성공=5514, 실패=4) | 24h 초과, 230샘플/h |
| 223220 | 11/23 | **진행중** | 16590~ (resume) | 남은 ~1,051개, 약 4.5h 예상 |

- **속도**: 약 232샘플/h (일정)
- **로그 경로**: `working_dir/logs/<JOB_ID>-phase33-vlm-extract.out`
- **결과 경로**: `/local_datasets/cyclamen/202609/phase33_v3/descriptions_training.jsonl`
- **백업 경로**: `outputs/phase33_v3/`

## 4. 실험 결과 및 성능 (Results)
- (추출 완료 후 기록 예정)

## 5. 결론 및 향후 계획 (Next Step)
- 추출 완료 후 텍스트 품질 검수
- Phase 34: 필요시 상위 VLM(InternVL2-26B 등)으로 재추출
- 추출된 텍스트 기반 RAG 과실비율 reasoning 실험
