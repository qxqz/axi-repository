# [실험36] 261125 - LLaVA-OneVision-2-8B 텍스트 추출

## 1. 개요 및 목적 (Why)
- **시도 배경**: Phase 33에서 Qwen2.5-VL-7B 사용 시 비전 품질이 낮아 텍스트 기반 과실비율 추정(Phase 35) MAE 26.89에 그침. Vision encoder 품질이 근본 원인.
- **가설**: LLaVA-OneVision-2-8B (Codec-stream tokenization + 3D RoPE, 비디오 이해 SOTA)로 교체하면 사고 장면 인식 정확도가 올라가고, 동일 RAG/MLP 파이프라인에서 MAE < 20 달성 가능.

## 2. 주요 변경 사항 (What)
- **코드/설정 변경점**:
  - `src/phase36_internvl3_extract.py`: 신규 — LLaVA-OV2-8B 4bit 추출 파이프라인
  - 모델: `lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct` (4bit NF4)
  - 프레임 해상도: 448→672 (LLaVA-OV2 권장)
  - 프롬프트: Phase 33과 동일 구조, 시스템 프롬프트 영어화
- **사용한 Slurm 스크립트**: `scripts/phase36_test.sh` (5샘플 테스트)

## 3. 실험 결과 및 성능 (Results)

### Job 제출 기록
| Job ID | 제출 시각 | 스크립트 | 변경 사항 | 로그 |
|--------|----------|---------|----------|------|
| 223981 | 2026-11-25 | `scripts/phase36_test.sh` | 5샘플 테스트 초기 | `logs/223981-phase36-test.out` |
| 223983 | 2026-11-25 | `scripts/phase36_test.sh` | transformers 5.20.2 — PyTorch 2.3 비호환 | `logs/223983-phase36-test.out` |
| 223986 | 2026-11-25 | `scripts/phase36_test.sh` | transformers 4.49 — internvl model_type 미지원 | `logs/223986-phase36-test.out` |
| 224022 | 2026-11-25 | `scripts/phase36_test.sh` | transformers 4.54.1 — InternVL3-8B-hf 로드 성공, images kwarg 중복 에러 | `logs/224022-phase36-test.out` |
| 224023 | 2026-11-25 | `scripts/phase36_test.sh` | images→messages 내 포함 방식, dtype mismatch | `logs/224023-phase36-test.out` |
| 224039 | 2026-11-25 | `scripts/phase36_test.sh` | dtype float16 변환 — **5/5 성공** ✅ | `logs/224039-phase36-test.out` |
| 224058 | 2026-11-25 | `scripts/phase36_extract_train.sh` | Training 전체 17,641개 추출 (resume 모드) | `logs/224058-phase36-train.out` |

### 테스트 결과 (Job 224039)
- **5/5 성공**, 파싱에러 0건
- GPU 메모리: 5.3GB (12GB 중), 샘플당 ~12초
- JSON 구조화 품질 양호 (도로유형, 행동시퀀스, 과실단서 등)
- transformers 4.54.1 + PyTorch 2.3.0 + InternVL3-8B-hf 4bit 확정

### 전체 추출 예상
- Training 17,641개: ~59시간 (24h 제한 → 2~3회 resume 필요)
- Validation 2,206개: ~7.4시간 (1회 완료 가능)

## 4. 결론 및 향후 계획 (Next Step)
- 테스트 성공 시 → 전체 Training/Validation 추출 스크립트 제출
- 추출 완료 후 → Phase 35 RAG/MLP 파이프라인에 연결하여 MAE 비교
