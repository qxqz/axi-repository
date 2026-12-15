# Phase 5: 행동 기반 매칭

## 문제
Phase 4의 feature scoring이 A/B 차량 시점을 구분하지 못해 정확도 저하.

## 해결
차량별 행동 패턴을 분리하여 매칭하는 방식으로 전환. 근본적 한계(영상에서 법적 행동을 판별 불가)를 확인하고, Phase 6부터 딥러닝 end-to-end 접근으로 방향 전환.

## 관련 파일
- `src/phase5_progress_matching.py`
