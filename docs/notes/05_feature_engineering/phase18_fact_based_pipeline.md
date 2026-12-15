# Phase 18: Fact-Based Rule Engine 파이프라인

## 문제
Phase 6~17 end-to-end 딥러닝이 MAE ~20에서 plateau. 해석 가능한 접근 필요. Oracle 평가에서 GT feature만 주면 MAE≈0 확인 → feature 분류가 병목.

## 해결
CV로 사실(fact) 추출 (추돌, 신호, 모션, 중앙선, 우선순위) → 33개 규칙 기반 knowledge base 매칭. MAE=31.98로 실패 — 상대 차량 정보 부재, 규칙 커버리지 부족.

## 관련 파일
- `src/models/rule_engine.py`
- `src/models/fact_extractor.py`
- `configs/rules.json`
