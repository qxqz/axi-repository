# Phase 2: iFinder 구조화 JSON 추출

## 문제
사고 영상에서 사고유형 분류에 필요한 구조화된 정보(객체, 장소, 행동 등)를 자동으로 추출할 방법이 없음.

## 해결
Qwen2.5-VL-7B-Instruct를 사용해 영상 프레임에서 구조화 JSON을 추출하는 iFinderExtractor 구현. JSON 파싱 실패율이 높아 후속 Phase에서 접근 방식 전환.

## 관련 파일
- `src/phase2_ifinder_extraction.py`
- `src/models/qwen_vlm_client.py`
