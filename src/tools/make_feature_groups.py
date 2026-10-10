"""Feature 그룹 축소 매핑 생성 스크립트.

hierarchy.json에서 각 feature의 negligence_A 분포를 분석하고,
과실비율 패턴이 유사한 feature끼리 그룹으로 병합한 매핑을 생성한다.

Usage:
    python src/tools/make_feature_groups.py [--analyze-only]
"""
import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple


def load_configs(repo_root: Path) -> Tuple[dict, dict]:
    """hierarchy.json과 mapping.json을 로드한다."""
    with open(repo_root / "configs" / "hierarchy.json", encoding="utf-8") as f:
        hierarchy = json.load(f)
    with open(repo_root / "configs" / "mapping.json", encoding="utf-8") as f:
        mapping = json.load(f)
    return hierarchy, mapping


def analyze_features(hierarchy: dict, mapping: dict) -> Dict[int, dict]:
    """각 feature_id별 negligence_A 분포를 분석한다.

    Returns:
        {feature_id: {"name": str, "object": str, "place": str,
                       "neg_values": [int], "mean": float, "min": int,
                       "max": int, "n_leaves": int}}
    """
    # feature 이름 → id 역매핑
    feat_name_to_id = {v: int(k) for k, v in mapping["feature"].items()}

    stats: Dict[int, dict] = {}

    for obj_name, places in hierarchy.items():
        for place_name, features in places.items():
            for feat_name, leaves in features.items():
                feat_id = feat_name_to_id.get(feat_name, -1)
                if feat_id < 0:
                    continue

                neg_values = []
                for leaf_key, leaf_data in leaves.items():
                    if isinstance(leaf_data, dict) and "negligence_A" in leaf_data:
                        neg_values.append(leaf_data["negligence_A"])

                if not neg_values:
                    continue

                if feat_id not in stats:
                    stats[feat_id] = {
                        "name": feat_name,
                        "object": obj_name,
                        "place": place_name,
                        "neg_values": neg_values,
                        "mean": sum(neg_values) / len(neg_values),
                        "min": min(neg_values),
                        "max": max(neg_values),
                        "range": max(neg_values) - min(neg_values),
                        "n_leaves": len(neg_values),
                    }
                else:
                    # 같은 feature가 여러 (object, place)에 등장할 수 있음
                    existing = stats[feat_id]
                    existing["neg_values"].extend(neg_values)
                    all_vals = existing["neg_values"]
                    existing["mean"] = sum(all_vals) / len(all_vals)
                    existing["min"] = min(all_vals)
                    existing["max"] = max(all_vals)
                    existing["range"] = max(all_vals) - min(all_vals)
                    existing["n_leaves"] = len(all_vals)

    return stats


def build_feature_groups(stats: Dict[int, dict]) -> Dict[str, any]:
    """수동 병합 규칙 기반으로 feature 그룹을 생성한다.

    병합 기준:
    1. 같은 도메인(object, place) + 과실비율 범위 유사
    2. 희소 feature(leaf 1~2개)는 가까운 그룹에 흡수
    3. 전범위(0~100) feature는 분리 유지
    """
    # 수동 병합 규칙 정의
    # (그룹명, [feature_id 리스트])
    manual_groups = [
        # === 차대차 / 직선도로 ===
        ("추돌계", [0, 41]),                    # 추돌사고 + 추돌 (고과실, 0~100)
        ("차로합류_열린문", [1, 2]),              # 단일값 20~40
        ("역주행_중앙선", [3]),                   # 0 고정 (B 전적 책임)
        ("교행_교행사고", [4]),                   # 50 고정
        ("추월_차로변경", [5, 6]),               # 전범위, 유사 패턴
        ("안전지대_정차출발", [7, 8]),            # 70~100 고과실
        ("긴급자동차", [9]),                      # 독립
        # === 차대차 / 교차로 (무신호) ===
        ("교차로_동일폭", [10, 29]),             # 동일폭도로 + 교차로동일폭
        ("교차로_대소로", [11, 28]),             # 대로와소로 + 교차로대소로
        ("일방통행", [13]),                       # 20/80 양극
        ("교차로내진로변경_차로폭", [14, 15]),    # 교차로 내 변경 계열
        ("회전각도_동시우회전", [16, 17]),        # 교차로 회전 계열
        # === 차대차 / 교차로 (신호) ===
        ("신호_측면진입", [18]),                  # 0~100 전범위
        ("신호_맞은편진입", [49]),                # 0~100 전범위
        ("비보호좌회전", [59]),                   # 80 고정
        ("신호편재", [60]),                       # 10~90
        ("노면표시위반", [50]),                   # 0~100
        # === 차대차 / 기타 도로 ===
        ("일시정지표지", [19]),                   # 독립
        ("차도_비차도진입", [20, 21]),            # 진입/진출 쌍
        ("주차장", [22]),                         # 25~30
        ("회전교차로", [23, 24]),                 # 1차로 + 2차로
        ("유턴구역", [48]),                       # 0~100
        # === 차대보행자 ===
        ("보행자_직선도로", [25, 30]),            # 직선도로 + 단일로중앙선없음
        ("보행자_교차로", [26, 27]),              # 통과 후/전
        ("보행자_횡단보도", [35, 36]),            # 통과 후/전
        ("보행자_보도", [31, 32, 33, 34]),        # 보도 계열
        # === 고속도로 ===
        ("고속도로_차로", [37, 38]),              # 주행차로 계열
        ("고속도로_합류_주정차", [39, 40]),       # 합류 + 주정차
        ("고속도로_추돌_낙하물", [42, 44]),       # 낙하물 + 갓길진로변경
        # === 차대이륜차 ===
        ("이륜차_마주보기", [45]),                # 독립
        ("이륜차_차로폭_정체", [46, 47]),         # 나란히 + 정체도로
        # === 차대자전거 ===
        ("자전거_마주보기_선후행", [52, 53]),      # 마주보기 + 선후행
        ("자전거_횡단도로_차로폭", [54, 55]),     # 횡단도로 + 차로폭
        ("자전거_전용도로", [56, 57, 58]),        # 전용도로 3종
        # === 보행자 기타 ===
        ("보행자_인도진입", [51]),                 # 독립
    ]

    # 매핑 검증 — 모든 feature가 포함되는지 확인
    all_feat_ids = set(stats.keys())
    assigned = set()
    for _, feat_ids in manual_groups:
        for fid in feat_ids:
            assigned.add(fid)

    unassigned = all_feat_ids - assigned
    if unassigned:
        print(f"[경고] 미할당 feature: {sorted(unassigned)}")
        for fid in sorted(unassigned):
            s = stats[fid]
            print(f"  id={fid} name={s['name']} mean={s['mean']:.1f} "
                  f"range={s['range']} n_leaves={s['n_leaves']}")

    # 그룹 매핑 생성
    feature_to_group: Dict[str, int] = {}
    group_to_features: Dict[str, List[int]] = {}
    group_names: Dict[str, str] = {}

    for gid, (gname, feat_ids) in enumerate(manual_groups):
        group_names[str(gid)] = gname
        group_to_features[str(gid)] = feat_ids
        for fid in feat_ids:
            feature_to_group[str(fid)] = gid

    # 대표 feature 선택 (그룹 내 leaf 수 가장 많은 feature)
    fg_representative: Dict[str, int] = {}
    for gid_str, feat_ids in group_to_features.items():
        best_fid = max(feat_ids, key=lambda fid: stats.get(fid, {}).get("n_leaves", 0))
        fg_representative[gid_str] = best_fid

    return {
        "version": "phase23",
        "n_groups": len(manual_groups),
        "group_to_features": group_to_features,
        "feature_to_group": feature_to_group,
        "group_names": group_names,
        "fg_representative": fg_representative,
    }


def print_analysis(stats: Dict[int, dict]) -> None:
    """Feature별 통계를 출력한다."""
    print(f"\n{'='*80}")
    print(f"Feature 분석 결과 (총 {len(stats)}개)")
    print(f"{'='*80}")
    print(f"{'ID':>3} {'이름':<30} {'Object':<10} {'Mean':>6} {'Min':>4} "
          f"{'Max':>4} {'Range':>5} {'Leaves':>6}")
    print("-" * 80)

    for fid in sorted(stats.keys()):
        s = stats[fid]
        name = s["name"][:28]
        obj = s["object"][:8]
        print(f"{fid:>3} {name:<30} {obj:<10} {s['mean']:>6.1f} "
              f"{s['min']:>4} {s['max']:>4} {s['range']:>5} {s['n_leaves']:>6}")


def print_groups(groups: dict, stats: Dict[int, dict]) -> None:
    """그룹 매핑을 출력한다."""
    print(f"\n{'='*80}")
    print(f"Feature 그룹 ({groups['n_groups']}개)")
    print(f"{'='*80}")

    for gid in range(groups["n_groups"]):
        gid_str = str(gid)
        gname = groups["group_names"][gid_str]
        feat_ids = groups["group_to_features"][gid_str]
        rep = groups["fg_representative"][gid_str]

        feat_names = [stats[fid]["name"][:20] for fid in feat_ids if fid in stats]
        total_leaves = sum(stats.get(fid, {}).get("n_leaves", 0) for fid in feat_ids)

        print(f"  G{gid:>2} [{gname:<20}] features={feat_ids} "
              f"rep={rep} leaves={total_leaves}")


def main():
    parser = argparse.ArgumentParser(description="Feature 그룹 매핑 생성")
    parser.add_argument("--analyze-only", action="store_true",
                        help="분석만 출력하고 파일 저장하지 않음")
    parser.add_argument("--repo-root", type=str, default=".",
                        help="프로젝트 루트 경로")
    args = parser.parse_args()

    repo_root = Path(args.repo_root)
    hierarchy, mapping = load_configs(repo_root)
    stats = analyze_features(hierarchy, mapping)

    print_analysis(stats)

    if args.analyze_only:
        return

    groups = build_feature_groups(stats)
    print_groups(groups, stats)

    # 저장
    out_path = repo_root / "configs" / "feature_groups.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(groups, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] 저장: {out_path}")
    print(f"  그룹 수: {groups['n_groups']}")
    print(f"  매핑된 feature: {len(groups['feature_to_group'])}개")


if __name__ == "__main__":
    main()
