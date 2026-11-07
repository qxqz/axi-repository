"""
mapping.json과 라벨 데이터 간의 불일치를 전수 분석하는 스크립트.

분석 항목:
1. 라벨에 있는 ID가 mapping에 없는 경우 (orphan IDs)
2. hierarchy에 있는 이름이 mapping에 없는 경우 (unmapped names)
3. mapping 내 동일 이름 복수 ID (duplicates)
4. hierarchy의 (feature, A, B) 조합이 라벨의 실제 (feature_id, a_id, b_id)와 매칭되지 않는 경우
5. leaf_to_negligence에서 빠지는 샘플 상세 분석
"""

import json
import sys
from pathlib import Path
from collections import Counter, defaultdict


def main():
    data_root = Path("/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터")
    repo_root = Path("/data/cyclamen/repos/202609/working_dir")

    hierarchy_path = repo_root / "hierarchy.json"
    mapping_path = repo_root / "configs" / "mapping.json"

    with open(hierarchy_path, "r", encoding="utf-8") as f:
        hierarchy = json.load(f)
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    # ========== 1. mapping 내부 분석 ==========
    print("=" * 60)
    print("[1] mapping.json 내부 중복/결번 분석")
    print("=" * 60)

    for cat in ["feature", "a_progress", "b_progress"]:
        name_to_ids = defaultdict(list)
        for id_, name in mapping[cat].items():
            name_to_ids[name].append(int(id_))
        dups = {n: ids for n, ids in name_to_ids.items() if len(ids) > 1}
        if dups:
            print(f"\n  [{cat}] 동일 이름에 복수 ID ({len(dups)}건):")
            for name, ids in sorted(dups.items()):
                print(f"    \"{name}\" -> IDs: {ids}")
        else:
            print(f"\n  [{cat}] 이름 중복 없음")

        # 결번 확인
        all_ids = sorted(int(k) for k in mapping[cat])
        max_id = max(all_ids)
        gaps = set(range(max_id + 1)) - set(all_ids)
        if gaps:
            print(f"  [{cat}] 결번 ID ({len(gaps)}개): {sorted(gaps)}")

    # ========== 2. hierarchy 이름 vs mapping 이름 ==========
    print("\n" + "=" * 60)
    print("[2] hierarchy.json 이름 중 mapping.json에 없는 것")
    print("=" * 60)

    map_feat = {v: int(k) for k, v in mapping["feature"].items()}
    map_a = {v: int(k) for k, v in mapping["a_progress"].items()}
    map_b = {v: int(k) for k, v in mapping["b_progress"].items()}

    hier_features = set()
    hier_a_names = set()
    hier_b_names = set()
    hier_leaves = []  # (feat_name, a_name, b_name, neg_a, neg_b, type_code)

    for obj_name, places in hierarchy.items():
        for place_name, features in places.items():
            for feat_name, types in features.items():
                hier_features.add(feat_name)
                for ab_key, leaf in types.items():
                    a_name = leaf["A"]
                    b_name = leaf["B"]
                    hier_a_names.add(a_name)
                    hier_b_names.add(b_name)
                    hier_leaves.append({
                        "feat": feat_name,
                        "a": a_name,
                        "b": b_name,
                        "neg_a": leaf["negligence_A"],
                        "neg_b": leaf["negligence_B"],
                        "type": leaf["type"],
                        "obj": obj_name,
                        "place": place_name,
                    })

    miss_f = sorted(hier_features - set(map_feat.keys()))
    miss_a = sorted(hier_a_names - set(map_a.keys()))
    miss_b = sorted(hier_b_names - set(map_b.keys()))

    print(f"\n  미등록 feature ({len(miss_f)}개): {miss_f}")
    print(f"  미등록 a_progress ({len(miss_a)}개):")
    for name in miss_a:
        print(f"    \"{name}\"")
    print(f"  미등록 b_progress ({len(miss_b)}개):")
    for name in miss_b:
        print(f"    \"{name}\"")

    # 미등록 이름을 포함하는 leaf type 수
    unmapped_leaves = []
    for leaf in hier_leaves:
        if (leaf["feat"] in miss_f or
            leaf["a"] in miss_a or
            leaf["b"] in miss_b):
            unmapped_leaves.append(leaf)
    print(f"\n  미등록 이름 포함 leaf type 수: {len(unmapped_leaves)} / {len(hier_leaves)}")

    # ========== 3. 실제 라벨 전수 조사 ==========
    print("\n" + "=" * 60)
    print("[3] 라벨 데이터 전수 조사")
    print("=" * 60)

    # leaf_to_negligence 구축 (현재 mapping 기준)
    leaf_to_neg = {}
    type_to_fab = {}
    for obj_name, places in hierarchy.items():
        for place_name, features in places.items():
            for feat_name, types in features.items():
                feat_id = map_feat.get(feat_name, -1)
                if feat_id < 0:
                    continue
                for ab_key, leaf in types.items():
                    a_id = map_a.get(leaf["A"], -1)
                    b_id = map_b.get(leaf["B"], -1)
                    if a_id < 0 or b_id < 0:
                        continue
                    leaf_to_neg[(feat_id, a_id, b_id)] = (
                        leaf["negligence_A"], leaf["negligence_B"]
                    )
                    type_to_fab[leaf["type"]] = (feat_id, a_id, b_id)

    print(f"  leaf_to_negligence 구축: {len(leaf_to_neg)}개 조합 (현재 mapping 기준)")
    print(f"  type_to_fab 구축: {len(type_to_fab)}개 type")

    # 라벨 파일 순회
    all_label_feat_ids = Counter()
    all_label_a_ids = Counter()
    all_label_b_ids = Counter()
    all_label_combos = Counter()  # (feat, a, b)
    all_label_types = Counter()   # traffic_accident_type

    orphan_feat_ids = Counter()  # mapping에 없는 ID
    orphan_a_ids = Counter()
    orphan_b_ids = Counter()
    no_negligence_combos = Counter()  # leaf_to_neg에 없는 조합

    total_samples = 0
    valid_samples = 0
    skip_no_label = 0
    skip_missing_field = 0
    skip_negative_id = 0
    skip_no_negligence = 0
    skip_orphan_mapping = 0

    # 매핑 역변환: ID → 이름
    id_to_feat = {int(k): v for k, v in mapping["feature"].items()}
    id_to_a = {int(k): v for k, v in mapping["a_progress"].items()}
    id_to_b = {int(k): v for k, v in mapping["b_progress"].items()}

    for split in ["Training", "Validation"]:
        split_num = {"Training": "1.Training", "Validation": "2.Validation"}[split]
        label_dir = data_root / split_num / "라벨_extracted"

        if not label_dir.exists():
            print(f"  WARNING: {label_dir} not found")
            continue

        label_files = sorted(label_dir.glob("*.json"))
        print(f"\n  [{split}] 라벨 파일 수: {len(label_files)}")

        for lf in label_files:
            total_samples += 1
            try:
                with open(lf, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                skip_no_label += 1
                continue

            video = data.get("video", {})
            try:
                feat_id = int(video.get("accident_place_feature", -1))
                a_id = int(video.get("vehicle_a_progress_info", -1))
                b_id = int(video.get("vehicle_b_progress_info", -1))
                type_code = int(video.get("traffic_accident_type", -1))
            except (ValueError, TypeError):
                skip_missing_field += 1
                continue

            if feat_id < 0 or a_id < 0 or b_id < 0:
                skip_negative_id += 1
                continue

            all_label_feat_ids[feat_id] += 1
            all_label_a_ids[a_id] += 1
            all_label_b_ids[b_id] += 1
            all_label_combos[(feat_id, a_id, b_id)] += 1
            all_label_types[type_code] += 1

            # mapping에 존재하는지
            feat_orphan = feat_id not in id_to_feat
            a_orphan = a_id not in id_to_a
            b_orphan = b_id not in id_to_b

            if feat_orphan:
                orphan_feat_ids[feat_id] += 1
            if a_orphan:
                orphan_a_ids[a_id] += 1
            if b_orphan:
                orphan_b_ids[b_id] += 1

            if feat_orphan or a_orphan or b_orphan:
                skip_orphan_mapping += 1
                continue

            # leaf_to_negligence에 있는지
            if (feat_id, a_id, b_id) not in leaf_to_neg:
                no_negligence_combos[(feat_id, a_id, b_id)] += 1
                skip_no_negligence += 1
                continue

            valid_samples += 1

    # ========== 결과 출력 ==========
    print("\n" + "=" * 60)
    print("[4] 분석 결과 요약")
    print("=" * 60)

    print(f"\n  전체 샘플: {total_samples}")
    print(f"  유효 샘플: {valid_samples} ({valid_samples*100/total_samples:.1f}%)")
    print(f"  탈락 상세:")
    print(f"    - 라벨 로드 실패: {skip_no_label}")
    print(f"    - 필드 누락/변환 실패: {skip_missing_field}")
    print(f"    - ID < 0: {skip_negative_id}")
    print(f"    - mapping 미등록 ID: {skip_orphan_mapping}")
    print(f"    - leaf_to_negligence 미매칭: {skip_no_negligence}")

    print(f"\n  --- mapping 미등록 ID (라벨에 존재하지만 mapping에 없음) ---")
    if orphan_feat_ids:
        print(f"  feature IDs ({len(orphan_feat_ids)}개):")
        for fid, cnt in orphan_feat_ids.most_common():
            print(f"    ID={fid}: {cnt}건")
    if orphan_a_ids:
        print(f"  a_progress IDs ({len(orphan_a_ids)}개):")
        for aid, cnt in orphan_a_ids.most_common():
            print(f"    ID={aid}: {cnt}건")
    if orphan_b_ids:
        print(f"  b_progress IDs ({len(orphan_b_ids)}개):")
        for bid, cnt in orphan_b_ids.most_common():
            print(f"    ID={bid}: {cnt}건")

    print(f"\n  --- leaf_to_negligence 미매칭 조합 (mapping은 있으나 hierarchy에 없음) ---")
    print(f"  미매칭 고유 조합 수: {len(no_negligence_combos)}")
    for (fid, aid, bid), cnt in no_negligence_combos.most_common(30):
        feat_name = id_to_feat.get(fid, f"?{fid}")
        a_name = id_to_a.get(aid, f"?{aid}")
        b_name = id_to_b.get(bid, f"?{bid}")
        # hierarchy에서 이 type이 어떤 negligence를 가져야 하는지
        print(f"    ({fid},{aid},{bid}) = ({feat_name} | {a_name} | {b_name}): {cnt}건")

    # ========== 5. hierarchy type_code vs 라벨 type_code 교차검증 ==========
    print(f"\n" + "=" * 60)
    print("[5] hierarchy type_code vs 라벨 type_code 교차검증")
    print("=" * 60)

    hier_types = set(leaf["type"] for leaf in hier_leaves)
    label_types = set(all_label_types.keys())

    in_hier_not_label = hier_types - label_types
    in_label_not_hier = label_types - hier_types

    print(f"  hierarchy에만 있는 type: {len(in_hier_not_label)}개")
    print(f"  라벨에만 있는 type: {len(in_label_not_hier)}개")
    if in_label_not_hier:
        print(f"  라벨에만 있는 type (상위 20):")
        for tc in sorted(in_label_not_hier):
            cnt = all_label_types[tc]
            print(f"    type={tc}: {cnt}건")

    # ========== 6. 라벨의 (feat, a, b) → hierarchy type_code 일치 검증 ==========
    # 라벨에서 type_code와 (feat, a, b)가 hierarchy와 일치하는지
    print(f"\n" + "=" * 60)
    print("[6] 라벨 (type_code, feat, a, b) 일관성 검증")
    print("=" * 60)

    # hierarchy에서 type → (feat_name, a_name, b_name)
    type_to_names = {}
    for leaf in hier_leaves:
        type_to_names[leaf["type"]] = (leaf["feat"], leaf["a"], leaf["b"])

    # 라벨에서 확인
    mismatch_count = 0
    mismatch_examples = []

    for split in ["Training", "Validation"]:
        split_num = {"Training": "1.Training", "Validation": "2.Validation"}[split]
        label_dir = data_root / split_num / "라벨_extracted"
        if not label_dir.exists():
            continue

        for lf in sorted(label_dir.glob("*.json")):
            try:
                with open(lf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                video = data.get("video", {})
                feat_id = int(video.get("accident_place_feature", -1))
                a_id = int(video.get("vehicle_a_progress_info", -1))
                b_id = int(video.get("vehicle_b_progress_info", -1))
                type_code = int(video.get("traffic_accident_type", -1))
            except Exception:
                continue

            if type_code < 0 or feat_id < 0:
                continue

            # hierarchy에서 이 type_code의 expected feat/a/b
            if type_code in type_to_fab:
                exp_feat, exp_a, exp_b = type_to_fab[type_code]
                if (feat_id, a_id, b_id) != (exp_feat, exp_a, exp_b):
                    mismatch_count += 1
                    if len(mismatch_examples) < 20:
                        mismatch_examples.append({
                            "file": lf.name,
                            "type": type_code,
                            "label": (feat_id, a_id, b_id),
                            "expected": (exp_feat, exp_a, exp_b),
                        })

    print(f"  type_code와 (feat,a,b) 불일치: {mismatch_count}건")
    for ex in mismatch_examples:
        print(f"    {ex['file']}: type={ex['type']}, "
              f"label={ex['label']}, expected={ex['expected']}")

    # JSON으로 상세 결과 덤프
    output = {
        "total_samples": total_samples,
        "valid_samples": valid_samples,
        "skip_orphan_mapping": skip_orphan_mapping,
        "skip_no_negligence": skip_no_negligence,
        "orphan_feat_ids": dict(orphan_feat_ids),
        "orphan_a_ids": dict(orphan_a_ids),
        "orphan_b_ids": dict(orphan_b_ids),
        "no_negligence_combos": {
            f"{fid},{aid},{bid}": cnt
            for (fid, aid, bid), cnt in no_negligence_combos.most_common()
        },
        "missing_features": miss_f,
        "missing_a_progress": miss_a,
        "missing_b_progress": miss_b,
        "unmapped_leaf_count": len(unmapped_leaves),
        "type_mismatch_count": mismatch_count,
    }

    out_path = repo_root / "outputs" / "mapping_gap_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n  상세 결과 저장: {out_path}")


if __name__ == "__main__":
    main()
