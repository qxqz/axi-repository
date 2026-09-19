"""Gradio UI — 교통사고 과실비율 추정 (HITL 2단계 파이프라인).

흐름:
    1단계: 영상 업로드 → CLIP이 object/place 예측 → 유저가 드롭다운으로 확정
    2단계: SlowFast가 feature 전체 예측 (신뢰도 순) → 유저가 feature 선택
           → a/b 드롭다운 자동 갱신 → 유저 확정 → 과실비율 알약 바 표시

사용법:
    python src/ui/app.py --mock
    python src/ui/app.py --port 7861
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr

_REPO_ROOT = Path(__file__).parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ui.clip_stage1 import DEFAULT_CLIP_CKPT, load_clip_model, predict_object_place
from src.ui.inference import DEFAULT_CKPT_PATH, load_model, predict_video, predict_video_with_feature

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

MAPPING_PATH  = str(_REPO_ROOT / "configs" / "mapping.json")
HIERARCHY_PATH = str(_REPO_ROOT / "configs" / "hierarchy.json")

# ── 전역 상태 ──────────────────────────────────────────────────────────────
_clip_ctx: Optional[Dict] = None
_sf_ctx:   Optional[Dict] = None
_clip_ckpt_loaded: str = ""
_sf_ckpt_loaded:   str = ""
_MOCK_MODE: bool = False
_h_index:  Optional[Dict] = None
_mapping:  Optional[Dict] = None
# object → 유효 place 이름 목록 (hierarchy에 실제 존재하는 조합만)
_object_to_places: Dict[str, List[str]] = {}


# ── 계층 인덱스 빌드 (torch 불필요) ─────────────────────────────────────────

def _build_hierarchy_index(hierarchy: Dict, mapping: Dict) -> Dict:
    object_to_id    = {v: int(k) for k, v in mapping["object"].items()}
    place_to_id     = {v: int(k) for k, v in mapping["place"].items()}
    feature_to_id   = {v: int(k) for k, v in mapping["feature"].items()}
    a_progress_to_id = {v: int(k) for k, v in mapping["a_progress"].items()}
    b_progress_to_id = {v: int(k) for k, v in mapping["b_progress"].items()}

    existing_groups = set()
    for obj_name in hierarchy:
        obj_id = object_to_id.get(obj_name, -1)
        if obj_id < 0:
            continue
        for place_name in hierarchy[obj_name]:
            place_id = place_to_id.get(place_name, -1)
            if place_id < 0:
                continue
            existing_groups.add(obj_id * 15 + place_id)

    group_ids_sorted   = sorted(existing_groups)
    raw_gid_to_group_id = {raw: idx for idx, raw in enumerate(group_ids_sorted)}
    num_groups = len(group_ids_sorted)

    group_to_features: Dict[int, List] = {i: [] for i in range(num_groups)}
    feature_to_a: Dict[int, List] = {}
    feature_to_b: Dict[int, List] = {}
    leaf_to_negligence: Dict = {}

    for obj_name, places in hierarchy.items():
        obj_id = object_to_id.get(obj_name, -1)
        if obj_id < 0:
            continue
        for place_name, features in places.items():
            place_id = place_to_id.get(place_name, -1)
            if place_id < 0:
                continue
            group_id = raw_gid_to_group_id[obj_id * 15 + place_id]
            for feat_name, ab_pairs in features.items():
                feat_id = feature_to_id.get(feat_name, -1)
                if feat_id < 0:
                    continue
                if feat_id not in group_to_features[group_id]:
                    group_to_features[group_id].append(feat_id)
                if feat_id not in feature_to_a:
                    feature_to_a[feat_id] = []
                if feat_id not in feature_to_b:
                    feature_to_b[feat_id] = []
                for ab_key, leaf in ab_pairs.items():
                    a_name, b_name = ab_key.split("|")
                    a_id = a_progress_to_id.get(a_name, -1)
                    b_id = b_progress_to_id.get(b_name, -1)
                    if a_id < 0 or b_id < 0:
                        continue
                    if a_id not in feature_to_a[feat_id]:
                        feature_to_a[feat_id].append(a_id)
                    if b_id not in feature_to_b[feat_id]:
                        feature_to_b[feat_id].append(b_id)
                    leaf_to_negligence[(feat_id, a_id, b_id)] = (
                        int(leaf["negligence_A"]), int(leaf["negligence_B"]),
                    )

    return {
        "object_to_id": object_to_id, "place_to_id": place_to_id,
        "feature_to_id": feature_to_id, "a_progress_to_id": a_progress_to_id,
        "b_progress_to_id": b_progress_to_id,
        "raw_gid_to_group_id": raw_gid_to_group_id,
        "group_to_features": group_to_features,
        "feature_to_a": feature_to_a, "feature_to_b": feature_to_b,
        "leaf_to_negligence": leaf_to_negligence,
        "num_groups": num_groups,
        "num_features": max(feature_to_id.values()) + 1,
        "num_a_progress": max(a_progress_to_id.values()) + 1,
        "num_b_progress": max(b_progress_to_id.values()) + 1,
    }


def _load_configs() -> None:
    global _h_index, _mapping, _object_to_places
    with open(MAPPING_PATH, encoding="utf-8") as f:
        _mapping = json.load(f)
    with open(HIERARCHY_PATH, encoding="utf-8") as f:
        hierarchy = json.load(f)
    _h_index = _build_hierarchy_index(hierarchy, _mapping)

    # object → 실제 존재하는 place 목록 (hierarchy 기준)
    place_to_id = _h_index["place_to_id"]
    for obj_name, places in hierarchy.items():
        valid = []
        for place_name in places:
            if place_name in place_to_id:
                valid.append(place_name)
        # place_id 순 정렬
        _object_to_places[obj_name] = sorted(valid, key=lambda p: place_to_id[p])

    logger.info(f"계층 인덱스 로드 완료: 그룹={_h_index['num_groups']} feature={_h_index['num_features']}")


# ── 헬퍼 ────────────────────────────────────────────────────────────────────

def _id_to_name(mapping_key: str, idx: int) -> str:
    return _mapping[mapping_key].get(str(idx), str(idx))

def _name_to_id(mapping_key: str, name: str) -> int:
    for k, v in _mapping[mapping_key].items():
        if v == name:
            return int(k)
    return -1

def _object_choices() -> List[str]:
    return [_mapping["object"][k] for k in sorted(_mapping["object"], key=int)]

def _place_choices_for_object(object_name: str) -> List[str]:
    """해당 object에서 실제 존재하는 place만 반환."""
    return _object_to_places.get(object_name, [])

def _feature_choices_for_group(object_name: str, place_name: str) -> List[str]:
    obj_id = _name_to_id("object", object_name)
    plc_id = _name_to_id("place", place_name)
    if obj_id < 0 or plc_id < 0:
        return []
    group_id = _h_index["raw_gid_to_group_id"].get(obj_id * 15 + plc_id)
    if group_id is None:
        return []
    return [_id_to_name("feature", fid) for fid in _h_index["group_to_features"].get(group_id, [])]

def _ab_choices_for_feature(feature_name: str) -> Tuple[List[str], List[str]]:
    feat_id = _name_to_id("feature", feature_name)
    if feat_id < 0:
        return [], []
    a_names = [_id_to_name("a_progress", aid) for aid in _h_index["feature_to_a"].get(feat_id, [])]
    b_names = [_id_to_name("b_progress", bid) for bid in _h_index["feature_to_b"].get(feat_id, [])]
    return a_names, b_names

def _lookup_negligence(feature_name: str, a_name: str, b_name: str) -> Tuple[int, int]:
    feat_id = _name_to_id("feature", feature_name)
    a_id    = _name_to_id("a_progress", a_name)
    b_id    = _name_to_id("b_progress", b_name)
    neg = _h_index["leaf_to_negligence"].get((feat_id, a_id, b_id))
    return neg if neg else (-1, -1)


# ── 과실비율 HTML 알약 바 ────────────────────────────────────────────────────

def _negligence_html(neg_a: int, neg_b: int) -> str:
    """A(빨강)/B(파랑) 알약형 바. 비율이 클수록 색 진하게."""
    if neg_a < 0:
        return "<p style='color:gray'>해당 조합의 과실비율 정보가 없습니다.</p>"

    # 과실 강도에 따라 채도 조절 (50% 기준 → 최소 채도, 100% → 최대)
    def _red(pct: int) -> str:
        intensity = int(80 + (pct / 100) * 175)  # 80~255
        return f"rgb({intensity}, {max(0, 80 - pct)}, {max(0, 80 - pct)})"

    def _blue(pct: int) -> str:
        intensity = int(80 + (pct / 100) * 175)
        return f"rgb({max(0, 80 - pct)}, {max(0, 80 - pct)}, {intensity})"

    a_color = _red(neg_a)
    b_color = _blue(neg_b)

    return f"""
<div style="margin-top:12px">
  <div style="
    display: flex;
    border-radius: 999px;
    overflow: hidden;
    height: 48px;
    font-size: 16px;
    font-weight: bold;
    color: white;
    box-shadow: 0 2px 8px rgba(0,0,0,0.25);
  ">
    <div style="
      width: {neg_a}%;
      background: {a_color};
      display: flex;
      align-items: center;
      justify-content: center;
      min-width: {2 if neg_a > 0 else 0}%;
    ">
      {"A " + str(neg_a) + "%" if neg_a >= 8 else ""}
    </div>
    <div style="
      width: {neg_b}%;
      background: {b_color};
      display: flex;
      align-items: center;
      justify-content: center;
      min-width: {2 if neg_b > 0 else 0}%;
    ">
      {"B " + str(neg_b) + "%" if neg_b >= 8 else ""}
    </div>
  </div>
  <div style="display:flex; justify-content:space-between; margin-top:6px; font-size:13px; color:#555">
    <span>A 차량: <b>{neg_a}%</b></span>
    <span>B 차량: <b>{neg_b}%</b></span>
  </div>
</div>
"""


# ── 모델 로드 헬퍼 ──────────────────────────────────────────────────────────

def _ensure_clip(ckpt_path: str) -> Optional[str]:
    global _clip_ctx, _clip_ckpt_loaded
    ckpt_path = ckpt_path.strip()
    if not ckpt_path:
        return "CLIP 체크포인트 경로를 입력하세요."
    if _clip_ctx and _clip_ckpt_loaded == ckpt_path:
        return None
    if not Path(ckpt_path).exists():
        return f"파일 없음: {ckpt_path}"
    try:
        _clip_ctx = load_clip_model(ckpt_path)
        _clip_ckpt_loaded = ckpt_path
        return None
    except Exception as e:
        _clip_ctx = None
        return f"CLIP 로드 실패: {e}"

def _ensure_sf(ckpt_path: str) -> Optional[str]:
    global _sf_ctx, _sf_ckpt_loaded
    ckpt_path = ckpt_path.strip()
    if not ckpt_path:
        return "SlowFast 체크포인트 경로를 입력하세요."
    if _sf_ctx and _sf_ckpt_loaded == ckpt_path:
        return None
    if not Path(ckpt_path).exists():
        return f"파일 없음: {ckpt_path}"
    try:
        _sf_ctx = load_model(ckpt_path)
        _sf_ckpt_loaded = ckpt_path
        return None
    except Exception as e:
        _sf_ctx = None
        return f"SlowFast 로드 실패: {e}"


# ── Gradio 콜백 ─────────────────────────────────────────────────────────────

def on_stage1(video_path, clip_ckpt):
    """1단계: CLIP → object/place 예측."""
    if video_path is None:
        return gr.update(value="영상을 먼저 업로드하세요."), gr.update(), gr.update(), gr.update()

    if _MOCK_MODE:
        obj_name = "차대차"
        plc_choices = _place_choices_for_object(obj_name)
        plc_name = plc_choices[0] if plc_choices else "직선도로"
        return (
            gr.update(value=f"[Mock] 객체: **{obj_name}** | 장소: **{plc_name}**"),
            gr.update(value=obj_name),
            gr.update(choices=plc_choices, value=plc_name),
            gr.update(value=""),
        )

    err = _ensure_clip(clip_ckpt)
    if err:
        return gr.update(value=f"오류: {err}"), gr.update(), gr.update(), gr.update()

    try:
        result = predict_object_place(video_path, _clip_ctx)
    except Exception as e:
        return gr.update(value=f"CLIP 추론 오류: {e}"), gr.update(), gr.update(), gr.update()

    obj_id, obj_name, obj_conf = result["object_top3"][0]
    plc_id, plc_name, plc_conf = result["place_top3"][0]
    plc_choices = _place_choices_for_object(obj_name)
    if plc_name not in plc_choices and plc_choices:
        plc_name = plc_choices[0]

    msg = f"1단계 완료 — 객체: **{obj_name}** ({obj_conf}%) | 장소: **{plc_name}** ({plc_conf}%) → 수정 후 2단계"
    return (
        gr.update(value=msg),
        gr.update(value=obj_name),
        gr.update(choices=plc_choices, value=plc_name),
        gr.update(value=""),
    )


def on_object_change(object_name):
    """object 변경 → place 선택지 갱신."""
    plc_choices = _place_choices_for_object(object_name)
    return gr.update(choices=plc_choices, value=plc_choices[0] if plc_choices else None)


def on_stage2(video_path, sf_ckpt, object_name, place_name):
    """2단계: SlowFast → feature 전체 예측 (신뢰도 순 정렬)."""
    if video_path is None:
        return gr.update(value="영상을 먼저 업로드하세요."), gr.update()

    all_features = _feature_choices_for_group(object_name, place_name)
    if not all_features:
        return gr.update(value=f"'{object_name}' + '{place_name}' 조합에 유효한 사고 특징이 없습니다."), gr.update()

    if _MOCK_MODE:
        # mock: 전체 feature에 임의 confidence 부여, 상위 3개 강조
        import random
        confs = {f: round(random.uniform(1, 30), 1) for f in all_features}
        top3 = all_features[:3]
        for i, f in enumerate(top3):
            confs[f] = round(60 - i * 15 + random.uniform(-2, 2), 1)
        choices = [f"{f}  ({confs[f]}%)" for f in sorted(all_features, key=lambda x: -confs[x])]
        return (
            gr.update(value=f"[Mock] 2단계 완료 — 전체 {len(all_features)}개 특징"),
            gr.update(choices=choices, value=choices[0]),
        )

    err = _ensure_sf(sf_ckpt)
    if err:
        return gr.update(value=f"오류: {err}"), gr.update()

    obj_id  = _name_to_id("object", object_name)
    plc_id  = _name_to_id("place", place_name)
    group_id = _h_index["raw_gid_to_group_id"].get(obj_id * 15 + plc_id, 0)

    try:
        results = predict_video(video_path, _sf_ctx, group_id=group_id, top_k=len(all_features))
    except Exception as e:
        return gr.update(value=f"SlowFast 추론 오류: {e}"), gr.update()

    # 모델 예측 결과: feature → confidence
    pred_conf = {r["feature"]: r["confidence"] for r in results if r["feature"] in all_features}
    # 예측에 없는 feature는 confidence 0
    for f in all_features:
        if f not in pred_conf:
            pred_conf[f] = 0.0

    sorted_feats = sorted(all_features, key=lambda x: -pred_conf[x])
    choices = [f"{f}  ({pred_conf[f]}%)" for f in sorted_feats]

    return (
        gr.update(value=f"2단계 완료 — 전체 {len(all_features)}개 특징 (신뢰도 순)"),
        gr.update(choices=choices, value=choices[0]),
    )


def on_feature_change(feature_choice):
    """feature 선택 변경 → a/b 드롭다운 갱신 (negligence 두 곳 초기화)."""
    if not feature_choice:
        return (
            gr.update(choices=[], value=None),
            gr.update(choices=[], value=None),
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=""),  # rerank_status
        )
    feature_name = feature_choice.split("  (")[0].strip()
    a_choices, b_choices = _ab_choices_for_feature(feature_name)
    return (
        gr.update(choices=a_choices, value=a_choices[0] if a_choices else None),
        gr.update(choices=b_choices, value=b_choices[0] if b_choices else None),
        gr.update(value=""),
        gr.update(value=""),
        gr.update(value=""),  # rerank_status 초기화
    )


def on_rerank_ab(video_path, sf_ckpt, object_name, place_name, feature_choice):
    """Head B/C 재추론: 선택된 feature_id를 gt_hard conditioning으로 재추론.

    Phase 11에서 학습된 GT-Conditioned 모델을 활용해 feature 확정 후
    더 정확한 a/b 예측을 수행한다.
    """
    if video_path is None:
        return (
            gr.update(value="영상을 먼저 업로드하세요."),
            gr.update(),
            gr.update(),
            gr.update(value=""),
            gr.update(value=""),
        )
    if not feature_choice:
        return (
            gr.update(value="사고 특징을 먼저 선택하세요."),
            gr.update(),
            gr.update(),
            gr.update(value=""),
            gr.update(value=""),
        )

    feature_name = feature_choice.split("  (")[0].strip()
    feat_id = _name_to_id("feature", feature_name)
    if feat_id < 0:
        return (
            gr.update(value=f"feature ID를 찾을 수 없음: {feature_name}"),
            gr.update(),
            gr.update(),
            gr.update(value=""),
            gr.update(value=""),
        )

    if _MOCK_MODE:
        a_choices, b_choices = _ab_choices_for_feature(feature_name)
        status_msg = f"[Mock] '{feature_name}' 기준 A/B 재추론 완료"
        return (
            gr.update(value=status_msg),
            gr.update(choices=a_choices, value=a_choices[0] if a_choices else None),
            gr.update(choices=b_choices, value=b_choices[0] if b_choices else None),
            gr.update(value=""),
            gr.update(value=""),
        )

    err = _ensure_sf(sf_ckpt)
    if err:
        return (
            gr.update(value=f"오류: {err}"),
            gr.update(),
            gr.update(),
            gr.update(value=""),
            gr.update(value=""),
        )

    obj_id = _name_to_id("object", object_name)
    plc_id = _name_to_id("place", place_name)
    group_id = _h_index["raw_gid_to_group_id"].get(obj_id * 15 + plc_id, 0)

    try:
        result = predict_video_with_feature(
            video_path, _sf_ctx, group_id=group_id,
            selected_feature_id=feat_id, top_k_ab=3,
        )
    except Exception as e:
        return (
            gr.update(value=f"재추론 오류: {e}"),
            gr.update(),
            gr.update(),
            gr.update(value=""),
            gr.update(value=""),
        )

    candidates = result.get("a_candidates", [])
    if not candidates:
        return (
            gr.update(value="유효한 a/b 조합이 없습니다."),
            gr.update(),
            gr.update(),
            gr.update(value=""),
            gr.update(value=""),
        )

    # 재추론 결과로 a_dd / b_dd를 Top-1으로 갱신하고, 목록은 Top-K 후보로 구성
    top1 = candidates[0]
    a_choices = [c["a_progress"] for c in candidates]
    b_progress_val = top1["b_progress"]

    # b 드롭다운: 해당 feature의 전체 유효 b 목록 유지, 재추론 Top-1으로 선택
    _, all_b_choices = _ab_choices_for_feature(feature_name)

    neg_html = _negligence_html(top1["neg_a"], top1["neg_b"])
    conf_info = f"a: {top1['a_confidence']}% / b: {top1['b_confidence']}%"
    status_msg = (
        f"재추론 완료 — '{feature_name}' | A: {top1['a_progress']} | B: {b_progress_val} "
        f"| 과실 {top1['neg_a']}:{top1['neg_b']} ({conf_info})"
    )

    return (
        gr.update(value=status_msg),
        gr.update(choices=a_choices, value=top1["a_progress"]),
        gr.update(choices=all_b_choices, value=b_progress_val),
        gr.update(value=neg_html),
        gr.update(value=neg_html),
    )


def on_ab_change(feature_choice, a_name, b_name):
    """a/b 선택 변경 → 과실비율 HTML 갱신 (데스크톱/모바일 동일 값)."""
    if not feature_choice or not a_name or not b_name:
        return gr.update(value=""), gr.update(value="")
    feature_name = feature_choice.split("  (")[0].strip()
    neg_a, neg_b = _lookup_negligence(feature_name, a_name, b_name)
    html = _negligence_html(neg_a, neg_b)
    return gr.update(value=html), gr.update(value=html)


_PLACEHOLDER_HTML = """
<div style="
  width:100%; aspect-ratio:16/9;
  background:#111; border-radius:10px;
  display:flex; align-items:center; justify-content:center;
  color:#444; font-size:13px; border:1px solid #2a2a2a;
  margin-top:12px;
">
  <div style="text-align:center">
    <div style="font-size:36px;margin-bottom:6px">🎬</div>
    <div>영상 미리보기</div>
    <div style="font-size:11px;margin-top:4px;color:#333">업로드된 영상은 서버에서 분석됩니다</div>
  </div>
</div>
"""

_EMPTY_NEGLIGENCE = "<p style='color:gray;margin-top:12px'>A/B 행동 선택 후 표시됩니다.</p>"

# ── UI 빌드 ─────────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    obj_choices = _object_choices()
    init_plc    = _place_choices_for_object(obj_choices[0])

    css = """
    /* 반응형: 768px 이하에서 우측 패널(placeholder 포함) 숨김 */
    @media (max-width: 768px) {
        .right-panel { display: none !important; }
        .neg-mobile  { display: block !important; }
    }
    @media (min-width: 769px) {
        .neg-mobile  { display: none !important; }
    }
    """

    with gr.Blocks(title="교통사고 과실비율 추정", css=css) as demo:

        gr.Markdown("## 교통사고 과실비율 추정")

        with gr.Accordion("⚙️ 체크포인트 설정", open=False):
            clip_ckpt_input = gr.Textbox(label="CLIP 체크포인트", value=DEFAULT_CLIP_CKPT)
            sf_ckpt_input   = gr.Textbox(label="SlowFast 체크포인트", value=DEFAULT_CKPT_PATH)

        with gr.Row(equal_height=False):

            # ── 왼쪽: 입력 + 버튼 (항상 표시) ──────────────────────────────
            with gr.Column(scale=1, min_width=340):

                video_input = gr.File(
                    label="블랙박스 영상 업로드 (.mp4 / .avi)",
                    file_types=["video"],
                )

                gr.Markdown("#### 1단계 — 장면 분석 (CLIP)")
                stage1_btn = gr.Button("장면 분석 실행", variant="primary", size="sm")
                status1    = gr.Markdown("*영상 업로드 후 실행하세요.*")
                object_dd  = gr.Dropdown(label="사고 객체", choices=obj_choices, value=obj_choices[0], interactive=True)
                place_dd   = gr.Dropdown(label="사고 장소", choices=init_plc, value=init_plc[0] if init_plc else None, interactive=True)

                gr.Markdown("#### 2단계 — 사고 특징 분석 (SlowFast)")
                stage2_btn = gr.Button("사고 특징 분석 실행", variant="primary", size="sm")
                status2    = gr.Markdown("")
                feature_dd = gr.Dropdown(label="사고 특징", choices=[], value=None, interactive=True)

                gr.Markdown("#### 3단계 — A/B 행동 재추론 (GT-Conditioned)")
                rerank_btn    = gr.Button("선택된 특징으로 A/B 재추론", variant="secondary", size="sm")
                rerank_status = gr.Markdown("")
                a_dd       = gr.Dropdown(label="A 차량 행동", choices=[], value=None, interactive=True)
                b_dd       = gr.Dropdown(label="B 차량 행동", choices=[], value=None, interactive=True)

                # 좁은 화면 전용 — 3단계 바로 아래 과실비율
                neg_mobile = gr.HTML(value="", elem_classes=["neg-mobile"])

            # ── 오른쪽: 과실비율 + placeholder (넓은 화면만) ─────────────────
            with gr.Column(scale=1, min_width=300, elem_classes=["right-panel"]):
                gr.Markdown("#### 과실비율")
                neg_desktop = gr.HTML(value=_EMPTY_NEGLIGENCE)
                gr.HTML(value=_PLACEHOLDER_HTML)

        # ── 이벤트 연결 ────────────────────────────────────────────────────

        stage1_btn.click(
            fn=on_stage1,
            inputs=[video_input, clip_ckpt_input],
            outputs=[status1, object_dd, place_dd, neg_desktop],
        )
        object_dd.change(fn=on_object_change, inputs=[object_dd], outputs=[place_dd])
        stage2_btn.click(
            fn=on_stage2,
            inputs=[video_input, sf_ckpt_input, object_dd, place_dd],
            outputs=[status2, feature_dd],
        )
        feature_dd.change(
            fn=on_feature_change,
            inputs=[feature_dd],
            outputs=[a_dd, b_dd, neg_desktop, neg_mobile, rerank_status],
        )
        # 3단계: 선택된 feature로 Head B/C GT-Conditioned 재추론
        rerank_btn.click(
            fn=on_rerank_ab,
            inputs=[video_input, sf_ckpt_input, object_dd, place_dd, feature_dd],
            outputs=[rerank_status, a_dd, b_dd, neg_desktop, neg_mobile],
        )
        a_dd.change(fn=on_ab_change, inputs=[feature_dd, a_dd, b_dd], outputs=[neg_desktop, neg_mobile])
        b_dd.change(fn=on_ab_change, inputs=[feature_dd, a_dd, b_dd], outputs=[neg_desktop, neg_mobile])

    return demo


# ── 진입점 ──────────────────────────────────────────────────────────────────

def main():
    global _MOCK_MODE

    parser = argparse.ArgumentParser()
    parser.add_argument("--clip_ckpt", default=DEFAULT_CLIP_CKPT)
    parser.add_argument("--sf_ckpt",   default=DEFAULT_CKPT_PATH)
    parser.add_argument("--port",  type=int, default=7860)
    parser.add_argument("--host",  default="0.0.0.0")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--mock",  action="store_true")
    args = parser.parse_args()

    _MOCK_MODE = args.mock
    _load_configs()

    if _MOCK_MODE:
        logger.info("Mock 모드 실행 중")
    else:
        for label, ckpt, fn in [("CLIP", args.clip_ckpt, _ensure_clip), ("SlowFast", args.sf_ckpt, _ensure_sf)]:
            err = fn(ckpt)
            if err:
                logger.warning(f"{label} 초기 로드 실패: {err}")
            else:
                logger.info(f"{label} 사전 로드 완료")

    build_ui().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
