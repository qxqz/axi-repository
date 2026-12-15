"""테스트셋(공식 Validation) 평가 스크립트.

학습에 사용하지 않은 공식 Validation 2,207건으로 모델 성능을 보고한다.
중앙값 기준선 MAE도 함께 출력.

사용법:
    python src/evaluate.py \
        --config configs/phase20_slowfast_fair.yaml \
        --checkpoint outputs/checkpoints/final/best_mae.pt
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml

from src.data.dataset_loader import load_dataset
from src.data.video_dataset_v2 import (
    VideoHierarchicalDataset,
    filter_valid_samples_v2,
)
from src.models.slowfast_classifier import (
    SlowFastHierarchicalClassifier,
    build_hierarchy_index,
)
from src.training.trainer import evaluate, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def compute_median_baseline_mae(
    train_items: list,
    test_items: list,
) -> float:
    """train set의 과실비율 중앙값으로 전부 예측했을 때의 MAE.

    Args:
        train_items: 학습 셋 (중앙값 계산용).
        test_items: 테스트 셋 (MAE 계산용).

    Returns:
        중앙값 기준선 MAE.
    """
    train_neg_values = [item["negligence_a"] for item in train_items]
    median_neg = float(np.median(train_neg_values))
    test_neg_values = [item["negligence_a"] for item in test_items]
    errors = [abs(v - median_neg) for v in test_neg_values]
    return float(np.mean(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description="테스트셋 평가")
    parser.add_argument("--config", type=str, required=True, help="YAML config 경로")
    parser.add_argument("--checkpoint", type=str, required=True, help="모델 checkpoint 경로")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # 매핑/계층 로드
    with open(cfg["config_refs"]["mapping"], encoding="utf-8") as f:
        mapping = json.load(f)
    with open(cfg["config_refs"]["hierarchy"], encoding="utf-8") as f:
        hierarchy = json.load(f)
    h_index = build_hierarchy_index(hierarchy, mapping)

    # Training 셋 로드 (중앙값 계산용)
    data_root = cfg["dataset"]["root"]
    object_id = cfg.get("object_id", 0)

    logger.info("Training 셋 로드 (중앙값 계산용)")
    train_samples = load_dataset(data_root, split="Training", cache=True)
    train_items = filter_valid_samples_v2(train_samples, h_index, object_id=object_id)
    logger.info(f"  Training 유효 샘플: {len(train_items)}")

    # Test 셋 (공식 Validation) 로드
    logger.info("Test 셋 로드 (공식 Validation)")
    test_samples = load_dataset(data_root, split="Validation", cache=True)
    test_items = filter_valid_samples_v2(test_samples, h_index, object_id=object_id)
    logger.info(f"  Test 유효 샘플: {len(test_items)}")

    # 중앙값 기준선
    median_mae = compute_median_baseline_mae(train_items, test_items)
    logger.info(f"  중앙값 기준선 MAE: {median_mae:.2f}")

    # DataLoader
    model_cfg = cfg["model"]
    test_ds = VideoHierarchicalDataset(
        test_items,
        t_slow=model_cfg.get("t_slow", 8),
        t_fast=model_cfg.get("t_fast", 32),
        slow_size=model_cfg.get("slow_size", 224),
        fast_size=model_cfg.get("fast_size", 96),
        late_bias=0.7,
        augment=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["training"].get("batch_size", 2),
        shuffle=False,
        num_workers=cfg["training"].get("num_workers", 2),
        pin_memory=True,
    )

    # 모델 초기화 & checkpoint 로드
    logger.info(f"Checkpoint 로드: {args.checkpoint}")
    model = SlowFastHierarchicalClassifier(
        num_groups=h_index["num_groups"],
        num_features=h_index["num_features"],
        num_a_progress=h_index["num_a_progress"],
        num_b_progress=h_index["num_b_progress"],
        feature_to_a=h_index["feature_to_a"],
        feature_to_b=h_index["feature_to_b"],
        group_to_features=h_index["group_to_features"],
        group_embed_dim=model_cfg.get("group_embed_dim", 32),
        feature_embed_dim=model_cfg.get("feature_embed_dim", 64),
        dropout=model_cfg.get("dropout", 0.3),
        leaf_to_negligence=h_index["leaf_to_negligence"],
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    logger.info(f"  로드 완료 (trained epoch={ckpt.get('epoch', '?')})")

    # 평가
    logger.info("테스트셋 평가 시작")
    metrics = evaluate(model, test_loader, device, h_index)

    # 결과 출력
    print("\n" + "=" * 60)
    print("=== 테스트셋 (공식 Validation) 평가 결과 ===")
    print(f"  모델 MAE:               {metrics['mae']:.2f}")
    print(f"  중앙값 기준선 MAE:      {median_mae:.2f}")
    print(f"  Feature 분류 정확도:    {metrics['feature_acc']:.4f}")
    print(f"  A 움직임 정확도:        {metrics['a_acc']:.4f}")
    print(f"  B 움직임 정확도:        {metrics['b_acc']:.4f}")
    print(f"  Feature Top-3 Recall:   {metrics['feat_top3_recall']:.4f}")
    print(f"  Neg ±10 Coverage(top3): {metrics['neg_coverage_10_top3']:.4f}")
    print(f"  ±10 이내:               {metrics['within_10']:.4f}")
    print(f"  ±20 이내:               {metrics['within_20']:.4f}")
    print(f"  테스트 샘플 수:         {metrics['n_samples']}")
    print("=" * 60)

    # 결과 저장
    output_dir = Path(cfg["output"]["result_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "model_mae": round(metrics["mae"], 2),
        "median_baseline_mae": round(median_mae, 2),
        **{k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
        "checkpoint": args.checkpoint,
        "config": args.config,
    }
    result_path = output_dir / "test_evaluation.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info(f"결과 저장: {result_path}")


if __name__ == "__main__":
    main()
