# Phase 29: POV 분리 평가

## 문제
Phase 25 궤적 인코더 실패 원인 분석. 1인칭(블랙박스)과 3인칭(CCTV) 영상에서 궤적의 의미가 다름.

## 해결
1POV(n=1,154) vs 3POV(n=165) 별도 평가. Phase 14: 1POV MAE=19.52, 3POV MAE=38.27. Phase 25: 3POV MAE=37.03(−1.24)로 CCTV에서만 미미한 궤적 효과 확인. 1POV에서는 ego motion이 궤적을 오염시킴.

## 관련 파일
- `src/phase10_eval.py` (POV split 지원)
