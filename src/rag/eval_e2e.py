"""RAG E2E 평가: 비디오 → Stage1(object/place) → Stage2(feature) → RAG 검색 → 과실비율.

Vision 예측을 쿼리로 사용하여 실제 파이프라인의 성능을 측정한다.
Oracle KB 평가(Phase 26)와의 차이가 vision 병목을 정량화한다.

사용법:
    python -u src/rag/eval_e2e.py \
        --clip_ckpt  outputs/checkpoints/clip_stage1/clip_accident_best.pt \
        --sf_ckpt    outputs/checkpoints/phase10_car/phase10_best.pt \
        --data_root  /data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터 \
        --split      Validation \
        --top_k_feat 3 \
        --top_k_rag  5
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_models(
    clip_ckpt: str,
    sf_ckpt: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """CLIP Stage1 + SlowFast Stage2 모델을 로드한다."""
    from src.ui.clip_stage1 import load_clip_model
    from src.ui.inference import load_model

    logger.info("=== CLIP Stage1 모델 로드 ===")
    clip_ctx = load_clip_model(clip_ckpt)
    logger.info("=== SlowFast Stage2 모델 로드 ===")
    sf_ctx = load_model(sf_ckpt)
    return clip_ctx, sf_ctx


def predict_single(
    video_path: str,
    clip_ctx: Dict[str, Any],
    sf_ctx: Dict[str, Any],
    mapping: Dict,
    top_k_feat: int = 3,
) -> Dict[str, Any]:
    """단일 비디오에 대해 object/place/feature를 예측한다.

    Returns:
        {
            "object_pred": str,       # 예: "차대차"
            "place_pred": str,        # 예: "직선도로"
            "object_id": int,
            "place_id": int,
            "group_id": int,          # object_id * 15 + place_id
            "feature_preds": [str],   # top-K feature 이름 리스트
            "feature_ids": [int],     # top-K feature ID 리스트
        }
    """
    import torch
    import torch.nn.functional as F
    from src.ui.clip_stage1 import predict_object_place
    from src.ui.inference import _extract_frames

    # Stage 1: CLIP → object, place
    s1_result = predict_object_place(video_path, clip_ctx, num_frames=4, top_k=1)
    object_id = s1_result["object_top3"][0][0]
    place_id = s1_result["place_top3"][0][0]
    object_name = s1_result["object_top3"][0][1]
    place_name = s1_result["place_top3"][0][1]
    raw_group_id = object_id * 15 + place_id

    # Stage 2: SlowFast → feature top-K
    model = sf_ctx["model"]
    cfg = sf_ctx["cfg"]
    device = sf_ctx["device"]
    h_index = sf_ctx["hierarchy_index"]
    id_to_feature = {int(k): v for k, v in mapping["feature"].items()}

    # raw group_id → 재매핑된 내부 group_id
    raw_to_gid = h_index["raw_gid_to_group_id"]
    if raw_group_id not in raw_to_gid:
        # 학습 데이터에 없는 object/place 조합 → 가장 가까운 group 사용
        group_id = 0
    else:
        group_id = raw_to_gid[raw_group_id]

    slow_t, fast_t = _extract_frames(video_path, cfg)
    slow_t = slow_t.to(device)
    fast_t = fast_t.to(device)
    grp_t = torch.tensor([group_id], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model(slow_t, fast_t, grp_t)

    feat_probs = F.softmax(out["logits_feature"], dim=1)[0].cpu()
    k = min(top_k_feat, feat_probs.size(0))
    topk = feat_probs.topk(k)

    feature_ids = topk.indices.tolist()
    feature_preds = [id_to_feature.get(fid, f"feature_{fid}") for fid in feature_ids]

    return {
        "object_pred": object_name,
        "place_pred": place_name,
        "object_id": object_id,
        "place_id": place_id,
        "group_id": group_id,
        "feature_preds": feature_preds,
        "feature_ids": feature_ids,
    }


def evaluate_e2e(
    clip_ckpt: str,
    sf_ckpt: str,
    data_root: str,
    split: str = "Validation",
    top_k_feat: int = 3,
    top_k_rag: int = 5,
    max_samples: int = 0,
    ablation: str = "none",
    enrich_query: bool = False,
    aggregate: str = "top1",
) -> None:
    """E2E 평가 실행.

    Args:
        ablation: 'none'=전체 예측, 'gt_s1'=GT object/place+예측 feature,
                  'gt_feat'=예측 object/place+GT feature, 'full_gt'=전체 GT(Oracle)
        enrich_query: feature별 KB parsed 키워드로 쿼리 보강
        aggregate: 'top1'=상위 1개, 'weighted_avg'=score 가중 평균
    """
    from src.data.dataset_loader import load_dataset
    from src.rag.retriever import HybridRetriever

    # 모델 로드
    clip_ctx, sf_ctx = load_models(clip_ckpt, sf_ckpt)
    mapping = sf_ctx["mapping"]

    # RAG retriever 로드
    logger.info("=== RAG Retriever 로드 ===")
    retriever = HybridRetriever()

    # 데이터셋 로드
    logger.info(f"=== 데이터셋 로드: {split} ===")
    samples = load_dataset(data_root, split=split.replace("2.", "").replace("/", ""))
    if max_samples > 0:
        samples = samples[:max_samples]
    logger.info(f"평가 대상: {len(samples)}건")

    # 평가
    errors_a = []
    errors_b = []
    object_correct = 0
    place_correct = 0
    total = 0
    failed = 0

    # GT label에서 object/place 매핑용
    id_to_object = {int(k): v for k, v in mapping["object"].items()}
    id_to_place = {int(k): v for k, v in mapping["place"].items()}
    # 역매핑: name → id
    object_to_id = {v: int(k) for k, v in mapping["object"].items()}
    place_to_id = {v: int(k) for k, v in mapping["place"].items()}
    id_to_feature = {int(k): v for k, v in mapping["feature"].items()}

    logger.info(f"=== Ablation 모드: {ablation} | enrich={enrich_query} | aggregate={aggregate} ===")
    start_time = time.time()

    for i, sample in enumerate(samples):
        gt_neg_a = sample.negligence_rate_a
        gt_neg_b = sample.negligence_rate_b

        # GT object/place 추출 (video_label.video에서) — int ID를 이름으로 변환
        vl = sample.video_label.get("video", {})
        gt_object_id = vl.get("accident_object", -1)
        gt_place_id = vl.get("accident_place", -1)
        try:
            gt_object = id_to_object.get(int(gt_object_id), "")
            gt_place = id_to_place.get(int(gt_place_id), "")
        except (ValueError, TypeError):
            gt_object = ""
            gt_place = ""

        try:
            pred = predict_single(
                sample.video_path, clip_ctx, sf_ctx, mapping, top_k_feat
            )
        except Exception as e:
            import traceback
            logger.warning(f"  [{i+1}] 예측 실패 ({sample.video_name}): {e}\n{traceback.format_exc()}")
            failed += 1
            # CUDA assert 발생 시 디바이스 상태 복구
            try:
                torch.cuda.synchronize()
            except RuntimeError:
                pass
            continue

        # GT feature 추출 (ablation용)
        gt_feature_id = vl.get("accident_place_feature", -1)
        try:
            gt_feature_name = id_to_feature.get(int(gt_feature_id), "")
        except (ValueError, TypeError):
            gt_feature_name = ""

        # ablation에 따라 쿼리 구성
        if ablation == "gt_s1":
            # GT object/place + 예측 feature
            rag_object = gt_object
            rag_place = gt_place
            rag_features = pred["feature_preds"]
        elif ablation == "gt_feat":
            # 예측 object/place + GT feature
            rag_object = pred["object_pred"]
            rag_place = pred["place_pred"]
            rag_features = [gt_feature_name] if gt_feature_name else pred["feature_preds"]
        elif ablation == "full_gt":
            # 전체 GT (Oracle 재현)
            rag_object = gt_object
            rag_place = gt_place
            rag_features = [gt_feature_name] if gt_feature_name else []
        else:
            # none: 전체 예측
            rag_object = pred["object_pred"]
            rag_place = pred["place_pred"]
            rag_features = pred["feature_preds"]

        # RAG 검색
        results = retriever.search_from_predictions(
            object_pred=rag_object,
            place_pred=rag_place,
            feature_preds=rag_features,
            top_k=top_k_rag,
            enrich_query=enrich_query,
            aggregate=aggregate,
        )

        if results:
            pred_neg_a = results[0]["fault_A"]
            pred_neg_b = results[0]["fault_B"]
        else:
            # 검색 결과 없으면 50/50 기본값
            pred_neg_a = 50
            pred_neg_b = 50

        errors_a.append(abs(pred_neg_a - gt_neg_a))
        errors_b.append(abs(pred_neg_b - gt_neg_b))

        # 디버그: 처음 5건 상세 출력
        if i < 5:
            logger.info(
                f"  [DEBUG {i}] GT=({gt_neg_a},{gt_neg_b}) "
                f"Pred=({pred_neg_a},{pred_neg_b}) "
                f"obj={pred['object_pred']}(gt={gt_object}) "
                f"place={pred['place_pred']}(gt={gt_place}) "
                f"feat={pred['feature_preds'][:2]} "
                f"rag_top1_score={results[0]['score']:.3f}" if results else
                f"  [DEBUG {i}] GT=({gt_neg_a},{gt_neg_b}) Pred=({pred_neg_a},{pred_neg_b}) NO RAG RESULTS"
            )

        # object/place 정확도
        if pred["object_pred"] == gt_object:
            object_correct += 1
        if pred["place_pred"] == gt_place:
            place_correct += 1
        total += 1

        if (i + 1) % 50 == 0:
            elapsed = time.time() - start_time
            eta = elapsed / (i + 1) * (len(samples) - i - 1)
            mae_a_so_far = np.mean(errors_a)
            mae_b_so_far = np.mean(errors_b)
            logger.info(
                f"  [{i+1}/{len(samples)}] "
                f"MAE(A)={mae_a_so_far:.2f} MAE(B)={mae_b_so_far:.2f} "
                f"obj_acc={object_correct/total:.3f} place_acc={place_correct/total:.3f} "
                f"ETA={eta/60:.1f}min"
            )

    # 최종 결과
    mae_a = np.mean(errors_a)
    mae_b = np.mean(errors_b)
    mae_avg = (mae_a + mae_b) / 2

    print(f"\n{'='*60}")
    print(f"RAG E2E 평가 결과 (split={split})")
    print(f"  ablation={ablation} enrich={enrich_query} aggregate={aggregate}")
    print(f"{'='*60}")
    print(f"  총 샘플: {len(samples)} | 성공: {total} | 실패: {failed}")
    print(f"  Stage1 Object Acc: {object_correct}/{total} = {object_correct/total*100:.1f}%")
    print(f"  Stage1 Place Acc:  {place_correct}/{total} = {place_correct/total*100:.1f}%")
    print(f"  MAE(A):   {mae_a:.2f}")
    print(f"  MAE(B):   {mae_b:.2f}")
    print(f"  MAE(avg): {mae_avg:.2f}")
    print(f"  소요시간: {(time.time() - start_time)/60:.1f}분")

    # 비교 기준
    print(f"\n  [참고] Phase 14 SlowFast only: MAE=19.82")
    print(f"  [참고] Phase 26 Oracle KB:     MAE=17.07")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG E2E 평가")
    parser.add_argument(
        "--clip_ckpt",
        type=str,
        default="/data/cyclamen/repos/202609/outputs/checkpoints/clip_stage1/clip_accident_best.pt",
    )
    parser.add_argument(
        "--sf_ckpt",
        type=str,
        default="/data/cyclamen/repos/202609/outputs/checkpoints/phase10_car/phase10_best.pt",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터",
    )
    parser.add_argument("--split", type=str, default="Validation")
    parser.add_argument("--top_k_feat", type=int, default=3)
    parser.add_argument("--top_k_rag", type=int, default=5)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument(
        "--ablation", type=str, default="none",
        choices=["none", "gt_s1", "gt_feat", "full_gt"],
        help="none=전체예측, gt_s1=GT obj/place, gt_feat=GT feature, full_gt=Oracle",
    )
    parser.add_argument(
        "--enrich_query", action="store_true",
        help="feature별 KB parsed 키워드로 쿼리 보강",
    )
    parser.add_argument(
        "--aggregate", type=str, default="top1",
        choices=["top1", "weighted_avg"],
        help="top1=상위 1개, weighted_avg=score 가중 평균",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_e2e(
        clip_ckpt=args.clip_ckpt,
        sf_ckpt=args.sf_ckpt,
        data_root=args.data_root,
        split=args.split,
        top_k_feat=args.top_k_feat,
        top_k_rag=args.top_k_rag,
        max_samples=args.max_samples,
        ablation=args.ablation,
        enrich_query=args.enrich_query,
        aggregate=args.aggregate,
    )
