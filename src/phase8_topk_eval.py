"""Phase 8 체크포인트에 대한 Top-K Recall / Coverage 분석.

HITL(Human-in-the-Loop) 파이프라인 설계 근거 수집용.

측정 지표:
    1. feature top-k recall
       모델이 제시한 상위 K개 feature 후보 중 GT feature가 포함될 확률.
       → Stage 2 UI에서 사용자가 고를 후보 목록의 품질.

    2. a_progress top-k recall
       top-1 feature 기준으로 마스킹한 a_progress logits에서
       상위 K개 후보 중 GT a_progress가 포함될 확률.
       → Stage 3 드롭다운의 품질.

    3. negligence top-k coverage
       top-K_f feature × top-K_a a_progress × top-K_b b_progress 조합 중
       leaf_to_negligence 룩업 결과가 GT ±threshold 이내인 경우가
       하나라도 존재할 확률.
       → 최종 과실비율 후보 목록의 품질.

실행:
    sbatch scripts/phase8_topk_eval.sh
"""

import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_loader import load_dataset
from src.data.video_dataset_v2 import (
    VideoHierarchicalDataset,
    filter_valid_samples_v2,
)
from src.models.slowfast_classifier import (
    SlowFastHierarchicalClassifier,
    build_hierarchy_index,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── 설정 ─────────────────────────────────────────────────────────────────────

CONFIG = {
    "dataset_root": (
        "/data/cyclamen/repos/blackbox-analysis/data/"
        "095.교통사고_영상_데이터/01.데이터"
    ),
    "mapping_path": "configs/mapping.json",
    "hierarchy_path": "configs/hierarchy.json",
    "checkpoint_path": (
        "/data/cyclamen/repos/202609/outputs/checkpoints/phase8_car/phase8_best.pt"
    ),
    "output_dir": "/data/cyclamen/repos/202609/outputs/topk_eval",
    # 차대차 전용
    "object_id": 0,
    # 측정할 K 값 목록
    "topk_list": [1, 3, 5, 10],
    # negligence coverage 허용 오차 (±N)
    "neg_thresholds": [0, 5, 10, 20],
    # negligence top-k 조합: feature × a × b 각각 몇 개씩
    "neg_topk_feat": 3,
    "neg_topk_a": 3,
    "neg_topk_b": 3,
    # 모델 하이퍼파라미터 (학습 시와 동일)
    "t_slow": 8,
    "t_fast": 32,
    "slow_size": 224,
    "fast_size": 96,
    "group_embed_dim": 32,
    "feature_embed_dim": 64,
    "dropout": 0.3,
    "batch_size": 4,
    "num_workers": 4,
    "val_ratio": 0.2,
    "seed": 42,
}


# ── 유틸리티 ─────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _stratified_split(
    items: List[Dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """group_id 기준 stratified train/val 분할 (학습 코드와 동일)."""
    rng = np.random.RandomState(seed)
    group_indices: Dict[int, List[int]] = defaultdict(list)
    for i, item in enumerate(items):
        group_indices[item["group_id"]].append(i)

    train_idx, val_idx = [], []
    for _gid, idxs in group_indices.items():
        idxs = list(idxs)
        rng.shuffle(idxs)
        n_val = max(1, int(len(idxs) * val_ratio))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])

    return [items[i] for i in train_idx], [items[i] for i in val_idx]


# ── 평가 루프 ─────────────────────────────────────────────────────────────────

def evaluate_topk(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    hierarchy_index: Dict,
    topk_list: List[int],
    neg_thresholds: List[int],
    neg_topk_feat: int,
    neg_topk_a: int,
    neg_topk_b: int,
) -> Dict:
    """Top-K recall 및 negligence coverage를 계산한다.

    Args:
        model: 로드된 SlowFastHierarchicalClassifier.
        loader: val DataLoader.
        device: 연산 디바이스.
        hierarchy_index: build_hierarchy_index 반환값.
        topk_list: 측정할 K 값 목록.
        neg_thresholds: negligence coverage 허용 오차 목록.
        neg_topk_feat: negligence 조합 계산 시 feature 후보 수.
        neg_topk_a: negligence 조합 계산 시 a_progress 후보 수.
        neg_topk_b: negligence 조합 계산 시 b_progress 후보 수.

    Returns:
        {
            "feature_topk_recall":   {k: float},
            "a_progress_topk_recall": {k: float},
            "b_progress_topk_recall": {k: float},
            "neg_coverage": {
                f"feat{neg_topk_feat}_a{neg_topk_a}_b{neg_topk_b}": {
                    f"within_{t}": float
                }
            },
            "n_samples": int,
        }
    """
    model.eval()
    leaf_to_neg = hierarchy_index["leaf_to_negligence"]
    feature_a_mask: torch.Tensor = model.feature_a_mask   # (num_feat, num_a)
    feature_b_mask: torch.Tensor = model.feature_b_mask   # (num_feat, num_b)

    max_k = max(topk_list)

    # 누적 카운터
    feat_hit = defaultdict(int)      # k → 맞은 수
    a_hit = defaultdict(int)
    b_hit = defaultdict(int)
    neg_hit = defaultdict(int)       # threshold → 맞은 수
    total = 0

    with torch.no_grad():
        for batch in loader:
            (slow_f, fast_f, grp_ids, feat_ids,
             a_ids, b_ids, neg_a, _neg_b) = batch

            slow_f = slow_f.to(device)
            fast_f = fast_f.to(device)
            grp_ids = grp_ids.to(device)

            out = model(slow_f, fast_f, grp_ids)

            # 마스킹 적용된 logits에서 top-k 추출
            logits_feat = out["logits_feature"]   # (B, num_feat)
            logits_a = out["logits_a"]            # (B, num_a)
            logits_b = out["logits_b"]            # (B, num_b)

            B = slow_f.size(0)
            actual_max_k = min(max_k, logits_feat.size(1))

            topk_feat_indices = torch.topk(
                logits_feat, k=actual_max_k, dim=1
            ).indices.cpu()   # (B, max_k)
            topk_a_indices = torch.topk(
                logits_a, k=min(max_k, logits_a.size(1)), dim=1
            ).indices.cpu()   # (B, max_k)
            topk_b_indices = torch.topk(
                logits_b, k=min(max_k, logits_b.size(1)), dim=1
            ).indices.cpu()   # (B, max_k)

            feat_ids_cpu = feat_ids.cpu()
            a_ids_cpu = a_ids.cpu()
            b_ids_cpu = b_ids.cpu()
            neg_a_cpu = neg_a.cpu()

            for i in range(B):
                gt_fid = feat_ids_cpu[i].item()
                gt_aid = a_ids_cpu[i].item()
                gt_bid = b_ids_cpu[i].item()
                gt_neg = neg_a_cpu[i].item()

                top_feats = topk_feat_indices[i].tolist()
                top_as = topk_a_indices[i].tolist()
                top_bs = topk_b_indices[i].tolist()

                # ── 1. feature top-k recall ────────────────────────────
                for k in topk_list:
                    if gt_fid in top_feats[:k]:
                        feat_hit[k] += 1

                # ── 2. a_progress top-k recall ────────────────────────
                # top-1 feature 기준으로 이미 마스킹된 logits_a 사용
                for k in topk_list:
                    if gt_aid in top_as[:k]:
                        a_hit[k] += 1

                # ── 3. b_progress top-k recall ────────────────────────
                for k in topk_list:
                    if gt_bid in top_bs[:k]:
                        b_hit[k] += 1

                # ── 4. negligence top-k coverage ──────────────────────
                # feat × a × b 조합 탐색 (마스크 재적용)
                # a/b 후보를 각 feature 후보별로 마스킹하여 재산출
                cand_negs: List[int] = []
                for fid in top_feats[:neg_topk_feat]:
                    # fid 기준 a 마스크 적용 후 상위 neg_topk_a 재선택
                    a_mask = feature_a_mask[fid]          # (num_a,) bool
                    b_mask = feature_b_mask[fid]          # (num_b,) bool

                    masked_a_logits = logits_a[i].clone().cpu()
                    masked_a_logits[~a_mask.cpu()] = -1e9
                    top_as_for_fid = torch.topk(
                        masked_a_logits,
                        k=min(neg_topk_a, a_mask.sum().item()),
                    ).indices.tolist()

                    masked_b_logits = logits_b[i].clone().cpu()
                    masked_b_logits[~b_mask.cpu()] = -1e9
                    top_bs_for_fid = torch.topk(
                        masked_b_logits,
                        k=min(neg_topk_b, b_mask.sum().item()),
                    ).indices.tolist()

                    for aid in top_as_for_fid:
                        for bid in top_bs_for_fid:
                            neg_val = leaf_to_neg.get((fid, aid, bid))
                            if neg_val is not None:
                                cand_negs.append(neg_val[0])

                for t in neg_thresholds:
                    if any(abs(n - gt_neg) <= t for n in cand_negs):
                        neg_hit[t] += 1

                total += 1

    # ── 집계 ─────────────────────────────────────────────────────────────────
    feature_topk_recall = {k: feat_hit[k] / total for k in topk_list}
    a_progress_topk_recall = {k: a_hit[k] / total for k in topk_list}
    b_progress_topk_recall = {k: b_hit[k] / total for k in topk_list}

    neg_key = f"feat{neg_topk_feat}_a{neg_topk_a}_b{neg_topk_b}"
    neg_coverage = {
        neg_key: {f"within_{t}": neg_hit[t] / total for t in neg_thresholds}
    }

    return {
        "feature_topk_recall": feature_topk_recall,
        "a_progress_topk_recall": a_progress_topk_recall,
        "b_progress_topk_recall": b_progress_topk_recall,
        "neg_coverage": neg_coverage,
        "n_samples": total,
    }


# ── 출력 ─────────────────────────────────────────────────────────────────────

def print_results(results: Dict, config: Dict) -> None:
    n = results["n_samples"]
    topk_list = config["topk_list"]
    neg_thresholds = config["neg_thresholds"]
    neg_topk_feat = config["neg_topk_feat"]
    neg_topk_a = config["neg_topk_a"]
    neg_topk_b = config["neg_topk_b"]

    print("\n" + "=" * 65)
    print(f"=== Top-K Recall / Coverage  (n={n:,}) ===")
    print("=" * 65)

    # 1. feature recall
    print("\n[1] Feature Top-K Recall  (Stage 2 후보 목록 품질)")
    print(f"    {'K':<6}" + "".join(f"  top-{k:<4}" for k in topk_list))
    row = "    recall"
    for k in topk_list:
        row += f"  {results['feature_topk_recall'][k]:.2%}  "
    print(row)

    # 2. a_progress recall
    print("\n[2] A-Progress Top-K Recall  (Stage 3 드롭다운 품질)")
    print(f"    (top-1 feature 기준 마스킹 적용)")
    row = "    recall"
    for k in topk_list:
        row += f"  {results['a_progress_topk_recall'][k]:.2%}  "
    print(row)

    # 3. b_progress recall
    print("\n[3] B-Progress Top-K Recall")
    row = "    recall"
    for k in topk_list:
        row += f"  {results['b_progress_topk_recall'][k]:.2%}  "
    print(row)

    # 4. negligence coverage
    neg_key = f"feat{neg_topk_feat}_a{neg_topk_a}_b{neg_topk_b}"
    print(
        f"\n[4] Negligence Top-K Coverage"
        f"  (feat×{neg_topk_feat} × a×{neg_topk_a} × b×{neg_topk_b} 조합)"
    )
    print(f"    GT와의 허용 오차별 후보 커버 확률:")
    cov = results["neg_coverage"][neg_key]
    for t in neg_thresholds:
        label = "exact" if t == 0 else f"±{t}"
        print(f"      {label:<6}: {cov[f'within_{t}']:.2%}")

    print("=" * 65)


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main() -> None:
    set_seed(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    output_dir = Path(CONFIG["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── mapping / hierarchy 로드 ───────────────────────────────────────────
    logger.info("[1] mapping/hierarchy 로드")
    with open(CONFIG["mapping_path"], encoding="utf-8") as f:
        mapping = json.load(f)
    with open(CONFIG["hierarchy_path"], encoding="utf-8") as f:
        hierarchy = json.load(f)

    h_index = build_hierarchy_index(hierarchy, mapping)
    logger.info(
        f"  그룹: {h_index['num_groups']}, feature: {h_index['num_features']}, "
        f"a_progress: {h_index['num_a_progress']}, b_progress: {h_index['num_b_progress']}"
    )

    # ── 데이터셋 로드 ──────────────────────────────────────────────────────
    logger.info("[2] 데이터셋 로드")
    samples = load_dataset(
        CONFIG["dataset_root"],
        split="Training",
        cache=True,
    )
    logger.info(f"  총 샘플: {len(samples)}")

    items = filter_valid_samples_v2(
        samples, h_index, object_id=CONFIG.get("object_id")
    )
    logger.info(f"  유효 샘플 (차대차): {len(items)}")

    _, val_items = _stratified_split(
        items, val_ratio=CONFIG["val_ratio"], seed=CONFIG["seed"]
    )
    logger.info(f"  Val 샘플: {len(val_items)}")

    val_ds = VideoHierarchicalDataset(
        val_items,
        t_slow=CONFIG["t_slow"],
        t_fast=CONFIG["t_fast"],
        slow_size=CONFIG["slow_size"],
        fast_size=CONFIG["fast_size"],
        late_bias=0.7,
        augment=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=True,
    )

    # ── 모델 로드 ──────────────────────────────────────────────────────────
    logger.info("[3] 모델 로드")
    model = SlowFastHierarchicalClassifier(
        num_groups=h_index["num_groups"],
        num_features=h_index["num_features"],
        num_a_progress=h_index["num_a_progress"],
        num_b_progress=h_index["num_b_progress"],
        feature_to_a=h_index["feature_to_a"],
        feature_to_b=h_index["feature_to_b"],
        group_to_features=h_index["group_to_features"],
        group_embed_dim=CONFIG["group_embed_dim"],
        feature_embed_dim=CONFIG["feature_embed_dim"],
        dropout=CONFIG["dropout"],
        leaf_to_negligence=h_index["leaf_to_negligence"],
    ).to(device)

    ckpt = torch.load(
        CONFIG["checkpoint_path"], map_location=device, weights_only=True
    )
    model.load_state_dict(ckpt["model_state"])
    logger.info(
        f"  checkpoint epoch: {ckpt.get('epoch')}, "
        f"val_mae: {ckpt.get('val_mae'):.2f}"
    )

    # ── Top-K 평가 ─────────────────────────────────────────────────────────
    logger.info("[4] Top-K 평가 시작")
    results = evaluate_topk(
        model=model,
        loader=val_loader,
        device=device,
        hierarchy_index=h_index,
        topk_list=CONFIG["topk_list"],
        neg_thresholds=CONFIG["neg_thresholds"],
        neg_topk_feat=CONFIG["neg_topk_feat"],
        neg_topk_a=CONFIG["neg_topk_a"],
        neg_topk_b=CONFIG["neg_topk_b"],
    )

    # ── 결과 출력 & 저장 ───────────────────────────────────────────────────
    print_results(results, CONFIG)

    # JSON 직렬화를 위해 int 키를 str로 변환
    serializable = {
        "feature_topk_recall": {
            str(k): v for k, v in results["feature_topk_recall"].items()
        },
        "a_progress_topk_recall": {
            str(k): v for k, v in results["a_progress_topk_recall"].items()
        },
        "b_progress_topk_recall": {
            str(k): v for k, v in results["b_progress_topk_recall"].items()
        },
        "neg_coverage": results["neg_coverage"],
        "n_samples": results["n_samples"],
        "config": {
            k: v for k, v in CONFIG.items()
            if k not in ("dataset_root", "mapping_path", "hierarchy_path")
        },
    }

    out_path = output_dir / "topk_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    logger.info(f"결과 저장: {out_path}")


if __name__ == "__main__":
    main()
