"""단일 영상 → 과실비율 추정 추론 파이프라인.

UI에서 호출하는 진입점. 체크포인트를 로드해 캐싱하고,
영상 파일 하나에 대해 Top-K 후보(feature, a_progress, b_progress, 과실비율)를 반환한다.

사용 예:
    from src.ui.inference import load_model, predict_video

    ctx = load_model(ckpt_path="outputs/.../phase10_best.pt")
    results = predict_video("/path/to/video.mp4", ctx, top_k=3)
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# 프로젝트 루트를 sys.path에 추가 (어디서 실행해도 동작하도록)
_REPO_ROOT = Path(__file__).parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

logger = logging.getLogger(__name__)

# ImageNet 정규화 상수 (video_dataset_v2.py와 동일)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# 기본 config (체크포인트에 저장된 값이 있으면 덮어씀)
_DEFAULT_CFG = {
    "t_slow": 8,
    "t_fast": 32,
    "slow_size": 224,
    "fast_size": 96,
    "late_bias": 0.7,
    "group_embed_dim": 32,
    "feature_embed_dim": 64,
    "dropout": 0.3,
}

# 기본 체크포인트 경로 (UI Textbox 기본값으로 사용)
DEFAULT_CKPT_PATH = (
    "/data/cyclamen/repos/202609/outputs/checkpoints/phase10_car/phase10_best.pt"
)

MAPPING_PATH = str(_REPO_ROOT / "configs" / "mapping.json")
HIERARCHY_PATH = str(_REPO_ROOT / "configs" / "hierarchy.json")


def _sample_frame_indices(
    total_frames: int, n: int, late_bias: float
) -> List[int]:
    """후반부 편향 프레임 인덱스 샘플링 (video_dataset_v2.py와 동일)."""
    if total_frames <= n:
        idxs = list(range(total_frames))
        last = idxs[-1] if idxs else 0
        while len(idxs) < n:
            idxs.append(last)
        return idxs

    n_late = int(n * late_bias)
    n_early = n - n_late
    mid = total_frames // 2

    early_idxs = np.linspace(0, mid - 1, n_early, dtype=int).tolist()
    late_idxs = np.linspace(mid, total_frames - 1, n_late, dtype=int).tolist()
    return sorted(set(early_idxs + late_idxs))


def _read_frames(
    video_path: str, indices: List[int], size: int
) -> np.ndarray:
    """지정된 인덱스의 프레임을 읽고 ImageNet 정규화를 적용한다."""
    import cv2
    cap = cv2.VideoCapture(video_path)
    frames = []
    idx_set = set(indices)
    frame_idx = 0

    while cap.isOpened() and len(frames) < len(indices):
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in idx_set:
            frame = cv2.resize(frame, (size, size))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = frame.astype(np.float32) / 255.0
            frame = (frame - _MEAN) / _STD
            frames.append(frame)
        frame_idx += 1
    cap.release()

    if not frames:
        return np.zeros((len(indices), size, size, 3), dtype=np.float32)

    while len(frames) < len(indices):
        frames.append(frames[-1])

    return np.stack(frames, axis=0)


def _extract_frames(
    video_path: str, cfg: Dict[str, Any]
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """영상에서 Slow/Fast 프레임을 추출하고 텐서로 반환한다.

    Returns:
        slow_t: (1, T_slow, 3, H_slow, W_slow)
        fast_t: (1, T_fast, 3, H_fast, W_fast)
    """
    import cv2
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    total_frames = max(total_frames, 1)

    slow_indices = _sample_frame_indices(total_frames, cfg["t_slow"], cfg["late_bias"])
    fast_indices = _sample_frame_indices(total_frames, cfg["t_fast"], cfg["late_bias"])

    slow_arr = _read_frames(video_path, slow_indices, cfg["slow_size"])
    fast_arr = _read_frames(video_path, fast_indices, cfg["fast_size"])

    # (T, H, W, 3) → (1, T, 3, H, W)
    slow_t = torch.from_numpy(slow_arr).permute(0, 3, 1, 2).float().unsqueeze(0)
    fast_t = torch.from_numpy(fast_arr).permute(0, 3, 1, 2).float().unsqueeze(0)

    return slow_t, fast_t


def load_model(ckpt_path: str) -> Dict[str, Any]:  # noqa: C901
    """체크포인트를 로드하고 추론에 필요한 컨텍스트를 반환한다.

    반환값을 변수에 저장해두고 predict_video()에 재사용하면
    매 호출마다 모델을 다시 로드하지 않아도 된다.

    Args:
        ckpt_path: 체크포인트 파일 경로 (.pt).

    Returns:
        {
            "model": SlowFastHierarchicalClassifier,
            "hierarchy_index": Dict,
            "mapping": Dict,
            "cfg": Dict,
            "device": torch.device,
            "ckpt_path": str,
        }
    """
    import torch
    from src.models.slowfast_classifier import SlowFastHierarchicalClassifier, build_hierarchy_index

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[모델 로드] device={device} | ckpt={ckpt_path}")

    with open(MAPPING_PATH, encoding="utf-8") as f:
        mapping = json.load(f)
    with open(HIERARCHY_PATH, encoding="utf-8") as f:
        hierarchy = json.load(f)

    h_index = build_hierarchy_index(hierarchy, mapping)
    logger.info(
        f"  그룹={h_index['num_groups']} feature={h_index['num_features']} "
        f"a={h_index['num_a_progress']} b={h_index['num_b_progress']}"
    )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    saved_cfg = ckpt.get("config", {})
    cfg = {**_DEFAULT_CFG, **saved_cfg}

    model = SlowFastHierarchicalClassifier(
        num_groups=h_index["num_groups"],
        num_features=h_index["num_features"],
        num_a_progress=h_index["num_a_progress"],
        num_b_progress=h_index["num_b_progress"],
        feature_to_a=h_index["feature_to_a"],
        feature_to_b=h_index["feature_to_b"],
        group_to_features=h_index["group_to_features"],
        group_embed_dim=cfg["group_embed_dim"],
        feature_embed_dim=cfg["feature_embed_dim"],
        dropout=cfg["dropout"],
        leaf_to_negligence=h_index["leaf_to_negligence"],
    ).to(device)

    model.load_state_dict(ckpt["model_state"], strict=False)
    model.eval()
    logger.info(f"  체크포인트 로드 완료 (epoch={ckpt.get('epoch', '?')})")

    return {
        "model": model,
        "hierarchy_index": h_index,
        "mapping": mapping,
        "cfg": cfg,
        "device": device,
        "ckpt_path": ckpt_path,
        "ckpt_epoch": ckpt.get("epoch", -1),
    }


def predict_video(
    video_path: str,
    ctx: Dict[str, Any],
    group_id: int = 0,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """단일 영상에 대해 Top-K 과실비율 후보를 반환한다.

    Args:
        video_path: 분석할 영상 경로.
        ctx: load_model() 반환값.
        group_id: (object_id * 15 + place_id) 그룹 인덱스.
                  UI에서 GT 정보 없으면 0 (차대차/직선도로).
        top_k: 반환할 후보 수.

    Returns:
        길이 top_k 이하의 리스트. 각 원소:
        {
            "rank": int,               # 순위 (1-based)
            "feature": str,            # 사고 특징 이름
            "a_progress": str,         # A 차량 행동
            "b_progress": str,         # B 차량 행동
            "neg_a": int,              # A 과실 (0-100)
            "neg_b": int,              # B 과실 (0-100)
            "confidence": float,       # feature 예측 신뢰도 (softmax 확률)
        }
    """
    import torch
    import torch.nn.functional as F
    from src.models.slowfast_classifier import SlowFastHierarchicalClassifier

    model: SlowFastHierarchicalClassifier = ctx["model"]
    h_index: Dict = ctx["hierarchy_index"]
    mapping: Dict = ctx["mapping"]
    cfg: Dict = ctx["cfg"]
    device = ctx["device"]

    # mapping의 id→name 역변환 딕셔너리
    id_to_feature = {int(k): v for k, v in mapping["feature"].items()}
    id_to_a = {int(k): v for k, v in mapping["a_progress"].items()}
    id_to_b = {int(k): v for k, v in mapping["b_progress"].items()}
    leaf_to_neg = h_index["leaf_to_negligence"]

    # 프레임 추출
    try:
        slow_t, fast_t = _extract_frames(video_path, cfg)
    except Exception as e:
        logger.error(f"프레임 추출 실패: {e}")
        slow_t = torch.zeros(1, cfg["t_slow"], 3, cfg["slow_size"], cfg["slow_size"])
        fast_t = torch.zeros(1, cfg["t_fast"], 3, cfg["fast_size"], cfg["fast_size"])

    slow_t = slow_t.to(device)
    fast_t = fast_t.to(device)
    grp_t = torch.tensor([group_id], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model(slow_t, fast_t, grp_t)

    logits_feat = out["logits_feature"]   # (1, num_features)
    logits_a = out["logits_a"]            # (1, num_a_progress)
    logits_b = out["logits_b"]            # (1, num_b_progress)

    feat_probs = F.softmax(logits_feat, dim=1)[0].cpu()   # (num_features,)
    a_probs = F.softmax(logits_a, dim=1)[0].cpu()
    b_probs = F.softmax(logits_b, dim=1)[0].cpu()

    # feature Top-K 후보 추출
    k_feat = min(top_k, feat_probs.size(0))
    feat_topk = feat_probs.topk(k_feat)

    results = []
    rank = 1
    for feat_idx, feat_conf in zip(feat_topk.indices.tolist(), feat_topk.values.tolist()):
        # 해당 feature에 유효한 a/b 마스크 적용
        fa_mask = h_index["feature_to_a"].get(feat_idx, [])
        fb_mask = h_index["feature_to_b"].get(feat_idx, [])

        if not fa_mask or not fb_mask:
            continue

        # 유효 a/b 중 가장 높은 확률 선택
        fa_tensor = torch.tensor(fa_mask, dtype=torch.long)
        fb_tensor = torch.tensor(fb_mask, dtype=torch.long)

        valid_a_probs = a_probs[fa_tensor]
        valid_b_probs = b_probs[fb_tensor]

        best_a_local = valid_a_probs.argmax().item()
        best_b_local = valid_b_probs.argmax().item()

        best_a_id = fa_mask[best_a_local]
        best_b_id = fb_mask[best_b_local]

        neg = leaf_to_neg.get((feat_idx, best_a_id, best_b_id))
        if neg is None:
            # leaf_to_negligence에 없는 조합 — 건너뜀
            continue

        neg_a, neg_b = neg
        feature_name = id_to_feature.get(feat_idx, f"feature_{feat_idx}")
        a_name = id_to_a.get(best_a_id, f"a_{best_a_id}")
        b_name = id_to_b.get(best_b_id, f"b_{best_b_id}")

        results.append({
            "rank": rank,
            "feature": feature_name,
            "a_progress": a_name,
            "b_progress": b_name,
            "neg_a": neg_a,
            "neg_b": neg_b,
            "confidence": round(feat_conf * 100, 1),
        })
        rank += 1

        if rank > top_k:
            break

    return results


def predict_video_with_feature(
    video_path: str,
    ctx: Dict[str, Any],
    group_id: int,
    selected_feature_id: int,
    top_k_ab: int = 3,
) -> Dict[str, Any]:
    """HITL: 사람이 feature를 선택한 뒤 Head B/C를 재추론한다.

    Phase 11 GT-Conditioned 학습에서는 모델이 "정답 feature가 주어졌을 때
    a/b를 맞히는" 능력을 학습했으므로, 실제 선택된 feature_id를 conditioning으로
    넣어 재추론하면 Soft Embedding 방식보다 훨씬 정확한 a/b 예측이 가능하다.

    Args:
        video_path: 분석할 영상 경로.
        ctx: load_model() 반환값.
        group_id: (object_id * 15 + place_id) 그룹 인덱스.
        selected_feature_id: 사람이 선택한 feature의 내부 ID.
        top_k_ab: 반환할 a/b 후보 조합 수.

    Returns:
        {
            "feature_id": int,
            "a_candidates": [
                {
                    "rank": int,
                    "a_progress": str,
                    "b_progress": str,
                    "neg_a": int,
                    "neg_b": int,
                    "a_confidence": float,  # a_progress 예측 확률 (%)
                    "b_confidence": float,  # b_progress 예측 확률 (%)
                }
            ],
            "top1": {같은 구조},
        }
    """
    import torch
    import torch.nn.functional as F
    from src.models.slowfast_classifier import SlowFastHierarchicalClassifier

    model: SlowFastHierarchicalClassifier = ctx["model"]
    h_index: Dict = ctx["hierarchy_index"]
    mapping: Dict = ctx["mapping"]
    cfg: Dict = ctx["cfg"]
    device = ctx["device"]

    id_to_a = {int(k): v for k, v in mapping["a_progress"].items()}
    id_to_b = {int(k): v for k, v in mapping["b_progress"].items()}
    leaf_to_neg = h_index["leaf_to_negligence"]

    # 프레임 추출
    try:
        slow_t, fast_t = _extract_frames(video_path, cfg)
    except Exception as e:
        logger.error(f"프레임 추출 실패: {e}")
        slow_t = torch.zeros(1, cfg["t_slow"], 3, cfg["slow_size"], cfg["slow_size"])
        fast_t = torch.zeros(1, cfg["t_fast"], 3, cfg["fast_size"], cfg["fast_size"])

    slow_t = slow_t.to(device)
    fast_t = fast_t.to(device)
    grp_t = torch.tensor([group_id], dtype=torch.long, device=device)
    feat_id_t = torch.tensor([selected_feature_id], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model(
            slow_t, fast_t, grp_t,
            feature_ids=feat_id_t,
            conditioning_mode="gt_hard",
        )

    logits_a = out["logits_a"]   # (1, num_a_progress)
    logits_b = out["logits_b"]   # (1, num_b_progress)

    a_probs = F.softmax(logits_a, dim=1)[0].cpu()  # (num_a_progress,)
    b_probs = F.softmax(logits_b, dim=1)[0].cpu()

    # 선택된 feature에 유효한 a/b 조합만 후보로 구성
    fa_mask = h_index["feature_to_a"].get(selected_feature_id, [])
    fb_mask = h_index["feature_to_b"].get(selected_feature_id, [])

    if not fa_mask or not fb_mask:
        return {"feature_id": selected_feature_id, "a_candidates": [], "top1": None}

    # 유효 a/b 확률 추출
    fa_tensor = torch.tensor(fa_mask, dtype=torch.long)
    fb_tensor = torch.tensor(fb_mask, dtype=torch.long)
    valid_a_probs = a_probs[fa_tensor]
    valid_b_probs = b_probs[fb_tensor]

    # Top-K a 후보 × 각각의 Top-1 b 조합 생성
    k_a = min(top_k_ab, len(fa_mask))
    topk_a = valid_a_probs.topk(k_a)
    best_b_local = valid_b_probs.argmax().item()
    best_b_id = fb_mask[best_b_local]
    best_b_conf = round(valid_b_probs[best_b_local].item() * 100, 1)

    candidates = []
    for rank_idx, (a_local_idx, a_conf) in enumerate(
        zip(topk_a.indices.tolist(), topk_a.values.tolist())
    ):
        a_id = fa_mask[a_local_idx]
        neg = leaf_to_neg.get((selected_feature_id, a_id, best_b_id))
        if neg is None:
            continue
        neg_a, neg_b = neg
        candidates.append({
            "rank": rank_idx + 1,
            "a_progress": id_to_a.get(a_id, f"a_{a_id}"),
            "b_progress": id_to_b.get(best_b_id, f"b_{best_b_id}"),
            "neg_a": neg_a,
            "neg_b": neg_b,
            "a_confidence": round(a_conf * 100, 1),
            "b_confidence": best_b_conf,
        })

    top1 = candidates[0] if candidates else None
    return {"feature_id": selected_feature_id, "a_candidates": candidates, "top1": top1}
