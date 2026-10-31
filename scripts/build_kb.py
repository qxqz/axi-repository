"""과실비율 기준표 → 구조화된 Knowledge Base 변환 스크립트.

configs/hierarchy.json의 434개 사고 유형을 파싱하여
각 케이스를 구조화된 필드로 분해한다.
"""

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
HIERARCHY_PATH = REPO_ROOT / "configs" / "hierarchy.json"
OUTPUT_PATH = REPO_ROOT / "configs" / "knowledge_base.json"


# ──────────────────────────────────────────────
# 1. 신호 키워드 사전 (긴 것부터 매칭해야 함)
# ──────────────────────────────────────────────
SIGNAL_PATTERNS = [
    # 복합 신호 (긴 것 우선)
    ("녹색좌회전신호", "녹색좌회전신호"),
    ("녹색직진좌회전신호", "녹색직진좌회전신호"),
    ("녹색직진신호", "녹색직진신호"),
    ("녹색우회전신호", "녹색우회전신호"),
    ("적색우회전신호", "적색우회전신호"),
    ("황색우회전신호", "황색우회전신호"),
    ("녹색녹색점멸신호", "녹색~녹색점멸신호"),
    ("녹색점멸신호", "녹색점멸신호"),
    # 단순 신호
    ("녹색신호", "녹색신호"),
    ("적색신호", "적색신호"),
    ("황색신호", "황색신호"),
    ("무신호", "무신호"),
]

# 충돌 시점 신호 패턴
COLLISION_SIGNAL_PATTERNS = [
    ("적색신호충돌", "적색신호"),
    ("적색신호충격", "적색신호"),
    ("녹색신호충격", "녹색신호"),
    ("녹색녹색점멸포함신호충격", "녹색~녹색점멸신호"),
    ("녹색점멸신호충격", "녹색점멸신호"),
    ("황색신호충돌", "황색신호"),
]

# ──────────────────────────────────────────────
# 2. 행동 키워드 사전
# ──────────────────────────────────────────────
ACTION_KEYWORDS = [
    # 긴 것 우선
    "진로변경측면충돌",
    "진로변경",
    "차로변경",
    "좌회전",
    "우회전",
    "직진",
    "유턴",
    "후진",
    "추돌",
    "추월",
    "횡단",
    "정차",
    "주정차",
    "출발",
    "합류",
    "보행",
    "주행",
    "침범",
    "진입",
    "진행",
    "역주행",
    "회전",  # 회전교차로 내 회전
]

# ──────────────────────────────────────────────
# 3. 위치/방향 키워드
# ──────────────────────────────────────────────
POSITION_KEYWORDS = [
    "마주보며",
    "오른쪽도로에서",
    "왼쪽도로에서",
    "오른쪽에서",
    "왼쪽에서",
    "대로에서",
    "소로에서",
    "본선에서",
    "본선으로",
    "동일차로에서",
    "차도가아닌장소에서",
    "차도가아닌장소로",
    "차도가아닌장소에서차도로",
    "주차구역에서",
    "갓길에서",
    "갓길로",
    "차도에서",
    "인도에서",
    "보도",
    "차도의가장자리로",
    "차도의중앙부분",
    "보차도경계",
    "맞은편",
    "자동차를마주보며",
    "자전거를마주보며",
    "자동차좌측에서",
    "자전거좌측에서",
    "이륜차우측에서",
    "이륜차좌측에서",
    "차량우측에서",
    "차량좌측에서",
    "표지가없는도로에서",
    "정체차로에서",
    "정제차로에서",
    "정체도로사이에서",
    "통로",
]

# ──────────────────────────────────────────────
# 4. 시간 순서 키워드
# ──────────────────────────────────────────────
TIMING_KEYWORDS = [
    "선진입",
    "후진입",
    "동시진입",
    "동시",
    "선행",
    "후행",
]

# ──────────────────────────────────────────────
# 5. 도로 조건 키워드
# ──────────────────────────────────────────────
ROAD_CONDITION_KEYWORDS = [
    "중앙선을침범하여반대차로",
    "중앙선침범",
    "중앙선왼쪽통행",
    "실선중앙선",
    "점선중앙선",
    "실선",
    "안전지대벗어나기전",
    "안전지대벗어난후",
    "안전지대벗어나기후",
    "비보호좌회전",
    "비보호",
    "일시정지위반",
    "일방통행위반",
    "추월금지장소",
    "노면표시차로",
    "주행차로",
    "추월차로",
]

# ──────────────────────────────────────────────
# 6. 특수 조건 키워드
# ──────────────────────────────────────────────
SPECIAL_KEYWORDS = [
    "긴급자동차",
    "1차사고차량",
    "정차중문열림",
    "문열림",
    "낙화물",
    "적재물등의낙하",
    "이유없는고속도로보행",
    "차로감소도로",
    "상시유턴구역",
    "횡단보도",
    "보행자전용도로",
    "자전거전용도로",
    "자전거전용차로",
    "자전거우선도로",
    "자전거횡단도로",
    "회전교차로",
    "놀이누워있음또는유사한행위",
    "고장사무공무등",
]


def extract_signal(action: str) -> Tuple[Optional[str], str]:
    """행동 레이블에서 신호 상태를 추출하고 나머지를 반환."""
    remaining = action

    # 충돌시점 신호 먼저 제거 (뒤에서 매칭)
    collision_signal = None
    for pattern, normalized in COLLISION_SIGNAL_PATTERNS:
        if pattern in remaining:
            collision_signal = normalized
            remaining = remaining.replace(pattern, "", 1)
            break

    # 시작 신호 추출
    start_signal = None
    for pattern, normalized in SIGNAL_PATTERNS:
        if pattern in remaining:
            start_signal = normalized
            remaining = remaining.replace(pattern, "", 1)
            break

    return start_signal, collision_signal, remaining


def extract_keywords(action: str, keywords: List[str]) -> Tuple[List[str], str]:
    """키워드 리스트에서 매칭되는 것들을 추출."""
    found = []
    remaining = action
    for kw in keywords:
        if kw in remaining:
            found.append(kw)
            remaining = remaining.replace(kw, "", 1)
    return found, remaining


def extract_action(action: str) -> List[str]:
    """행동 키워드 추출. 매칭 후 remaining에서 제거하여 중복 방지."""
    found = []
    remaining = action
    for kw in ACTION_KEYWORDS:
        if kw in remaining:
            found.append(kw)
            remaining = remaining.replace(kw, "", 1)
    return found


def parse_action_label(action: str) -> Dict:
    """행동 레이블을 구조화된 필드로 분해."""
    result = {
        "raw": action,
        "signal": None,
        "collision_signal": None,
        "action": [],
        "position": [],
        "timing": [],
        "road_condition": [],
        "special": [],
    }

    # 신호 추출
    signal, collision_signal, remaining = extract_signal(action)
    result["signal"] = signal
    result["collision_signal"] = collision_signal

    # 특수 조건 (먼저 추출 — 길어서 다른 키워드와 겹칠 수 있음)
    specials, remaining = extract_keywords(remaining, SPECIAL_KEYWORDS)
    result["special"] = specials if specials else None

    # 도로 조건
    road_conds, remaining = extract_keywords(remaining, ROAD_CONDITION_KEYWORDS)
    result["road_condition"] = road_conds if road_conds else None

    # 위치/방향
    positions, remaining = extract_keywords(remaining, POSITION_KEYWORDS)
    result["position"] = positions if positions else None

    # 시간 순서
    timings, remaining = extract_keywords(remaining, TIMING_KEYWORDS)
    result["timing"] = timings if timings else None

    # 행동 (남은 문자열에서)
    actions = extract_action(remaining)
    result["action"] = actions if actions else None

    return result


def build_description(case: Dict) -> str:
    """구조화된 케이스로부터 자연어 description 생성."""
    parts_a = []
    parts_b = []
    pa = case["parsed_A"]
    pb = case["parsed_B"]

    # A 서술
    if pa.get("position"):
        parts_a.append(" ".join(pa["position"]))
    if pa.get("signal"):
        parts_a.append(pa["signal"] + "에")
    if pa.get("action"):
        parts_a.append(" ".join(pa["action"]))
    if pa.get("timing"):
        parts_a.append("(" + " ".join(pa["timing"]) + ")")
    if pa.get("road_condition"):
        parts_a.append("[" + " ".join(pa["road_condition"]) + "]")

    # B 서술
    if pb.get("position"):
        parts_b.append(" ".join(pb["position"]))
    if pb.get("signal"):
        parts_b.append(pb["signal"] + "에")
    if pb.get("action"):
        parts_b.append(" ".join(pb["action"]))
    if pb.get("timing"):
        parts_b.append("(" + " ".join(pb["timing"]) + ")")
    if pb.get("road_condition"):
        parts_b.append("[" + " ".join(pb["road_condition"]) + "]")

    place = case["place"]
    obj = case["object"]
    feature = case["feature"]

    desc = (
        f"{obj} 사고. {place}에서 {feature}. "
        f"A 차량: {' '.join(parts_a) if parts_a else case['A_raw']}. "
        f"B {'차량' if '보행' not in case['B_raw'] else '보행자'}: "
        f"{' '.join(parts_b) if parts_b else case['B_raw']}. "
        f"과실비율 A:{case['fault_A']} B:{case['fault_B']}."
    )
    return desc


def main() -> None:
    with open(HIERARCHY_PATH, "r", encoding="utf-8") as f:
        hierarchy = json.load(f)

    kb_entries = []
    parse_failures = []

    for obj, places in hierarchy.items():
        for place, features in places.items():
            for feat, leaves in features.items():
                for key, val in leaves.items():
                    if not isinstance(val, dict) or "type" not in val:
                        continue

                    parsed_a = parse_action_label(val["A"])
                    parsed_b = parse_action_label(val["B"])

                    entry = {
                        "type_id": val["type"],
                        "object": obj,
                        "place": place,
                        "feature": feat,
                        "A_raw": val["A"],
                        "B_raw": val["B"],
                        "parsed_A": parsed_a,
                        "parsed_B": parsed_b,
                        "fault_A": val["negligence_A"],
                        "fault_B": val["negligence_B"],
                    }

                    # description 생성
                    entry["description"] = build_description(entry)

                    kb_entries.append(entry)

                    # 파싱 품질 체크: action이 비어있으면 실패 후보
                    if not parsed_a.get("action") and not any([
                        parsed_a.get("special"),
                        parsed_a.get("road_condition"),
                    ]):
                        parse_failures.append(
                            f"  A 파싱 실패: type={val['type']} raw={val['A']}"
                        )
                    if not parsed_b.get("action") and not any([
                        parsed_b.get("special"),
                        parsed_b.get("road_condition"),
                    ]):
                        parse_failures.append(
                            f"  B 파싱 실패: type={val['type']} raw={val['B']}"
                        )

    # 저장
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(kb_entries, f, ensure_ascii=False, indent=2)

    print(f"KB 생성 완료: {len(kb_entries)}건 → {OUTPUT_PATH}")
    print()

    # 파싱 실패 리포트
    if parse_failures:
        print(f"파싱 주의 ({len(parse_failures)}건):")
        for pf in parse_failures:
            print(pf)
    else:
        print("파싱 실패 없음!")

    # 샘플 출력
    print("\n=== 샘플 출력 (5건) ===")
    samples = [kb_entries[0], kb_entries[5], kb_entries[40], kb_entries[100], kb_entries[200]]
    for s in samples:
        print(f"\n[type={s['type_id']}] {s['object']}/{s['place']}/{s['feature']}")
        print(f"  A: {s['A_raw']}")
        pa = s["parsed_A"]
        print(f"     → signal={pa['signal']} action={pa['action']} "
              f"position={pa['position']} timing={pa['timing']} "
              f"road={pa['road_condition']} special={pa['special']}")
        print(f"  B: {s['B_raw']}")
        pb = s["parsed_B"]
        print(f"     → signal={pb['signal']} action={pb['action']} "
              f"position={pb['position']} timing={pb['timing']} "
              f"road={pb['road_condition']} special={pb['special']}")
        print(f"  과실: A={s['fault_A']} B={s['fault_B']}")
        print(f"  desc: {s['description']}")


if __name__ == "__main__":
    main()
