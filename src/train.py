"""통합 학습 스크립트 — YAML config 기반.

사용법:
    python src/train.py --config configs/phase20_slowfast_fair.yaml
    python src/train.py --config configs/phase20_slowfast_fair.yaml --debug
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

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
from src.training.trainer import (
    build_focal_loss_from_items,
    compute_sample_weights,
    evaluate,
    set_seed,
    stratified_split,
    train_one_epoch,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """YAML config 파일 로드."""
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="통합 학습 스크립트")
    parser.add_argument("--config", type=str, required=True, help="YAML config 경로")
    parser.add_argument("--debug", action="store_true", help="디버그 모드 (100샘플, 3 epoch)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("seed", 42)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # 경로 설정
    data_root = cfg["dataset"]["root"]
    split = cfg["dataset"].get("split", "Training")
    mapping_path = cfg["config_refs"]["mapping"]
    hierarchy_path = cfg["config_refs"]["hierarchy"]

    checkpoint_dir = Path(cfg["output"]["checkpoint_dir"])
    output_dir = Path(cfg["output"]["result_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 매핑/계층 로드
    logger.info("매핑/계층 로드")
    with open(mapping_path, encoding="utf-8") as f:
        mapping = json.load(f)
    with open(hierarchy_path, encoding="utf-8") as f:
        hierarchy = json.load(f)
    h_index = build_hierarchy_index(hierarchy, mapping)
    logger.info(
        f"  그룹: {h_index['num_groups']} | feature: {h_index['num_features']} | "
        f"a_progress: {h_index['num_a_progress']} | b_progress: {h_index['num_b_progress']}"
    )

    # 데이터 로드
    logger.info(f"데이터 로드: {split}")
    samples = load_dataset(data_root, split=split, cache=True)
    logger.info(f"  총 샘플: {len(samples)}")

    if args.debug:
        samples = samples[:200]

    object_id = cfg.get("object_id", 0)
    items = filter_valid_samples_v2(samples, h_index, object_id=object_id)
    logger.info(f"  유효 샘플: {len(items)}")

    if args.debug:
        items = items[:100]

    if len(items) == 0:
        logger.error("유효 샘플이 없습니다.")
        return

    # Train/Val split
    val_ratio = cfg["training"].get("val_ratio", 0.2)
    split_key = cfg["training"].get("split_key", "group_id")
    train_items, val_items = stratified_split(items, val_ratio=val_ratio, seed=seed, key=split_key)
    logger.info(f"  Train: {len(train_items)}, Val: {len(val_items)}")

    # DataLoader
    model_cfg = cfg["model"]
    t_slow = model_cfg.get("t_slow", 8)
    t_fast = model_cfg.get("t_fast", 32)
    slow_size = model_cfg.get("slow_size", 224)
    fast_size = model_cfg.get("fast_size", 96)

    train_ds = VideoHierarchicalDataset(
        train_items, t_slow=t_slow, t_fast=t_fast,
        slow_size=slow_size, fast_size=fast_size,
        late_bias=0.7, augment=True,
    )
    val_ds = VideoHierarchicalDataset(
        val_items, t_slow=t_slow, t_fast=t_fast,
        slow_size=slow_size, fast_size=fast_size,
        late_bias=0.7, augment=False,
    )

    batch_size = cfg["training"].get("batch_size", 2)
    num_workers = cfg["training"].get("num_workers", 2)

    weights = compute_sample_weights(train_items)
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    # FocalLoss
    focal_gamma = cfg["training"].get("focal_gamma", 2.0)
    focal_alpha_cap = cfg["training"].get("focal_alpha_cap", 100)

    focal_feat = build_focal_loss_from_items(
        train_items, h_index["num_features"],
        gamma=focal_gamma, alpha_cap=focal_alpha_cap, id_key="feature_id",
    ).to(device)
    focal_a = build_focal_loss_from_items(
        train_items, h_index["num_a_progress"],
        gamma=focal_gamma, alpha_cap=focal_alpha_cap, id_key="a_progress_id",
    ).to(device)
    focal_b = build_focal_loss_from_items(
        train_items, h_index["num_b_progress"],
        gamma=focal_gamma, alpha_cap=focal_alpha_cap, id_key="b_progress_id",
    ).to(device)

    # 모델
    logger.info("모델 초기화")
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

    # Warm-start
    resume_path = cfg.get("resume_checkpoint")
    if resume_path and Path(resume_path).exists():
        logger.info(f"  warm-start: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
        if missing:
            logger.warning(f"  missing keys: {missing[:5]}")
        logger.info(f"  가중치 로드 완료 (epoch={ckpt.get('epoch', '?')})")

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  총 파라미터: {total_params:,}")

    # Optimizer
    lr_head = cfg["training"].get("lr_head", 3e-4)
    lr_backbone = cfg["training"].get("lr_backbone", 1e-5)
    weight_decay = cfg["training"].get("weight_decay", 1e-4)
    backbone_warmup_epochs = cfg["training"].get("backbone_warmup_epochs", 3)

    model.unfreeze_backbone()
    head_params = (
        list(model.head_a.parameters()) +
        list(model.head_b.parameters()) +
        list(model.head_c.parameters()) +
        list(model.group_embed.parameters()) +
        list(model.feature_embed.parameters())
    )
    backbone_params = (
        list(model.slow_pathway.parameters()) +
        list(model.fast_pathway.parameters())
    )
    optimizer = torch.optim.Adam(
        [
            {"params": backbone_params, "lr": 0.0},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )

    # 학습 루프
    epochs = cfg["training"].get("epochs", 40)
    patience = cfg["training"].get("patience", 10)
    grad_accum_steps = cfg["training"].get("grad_accum_steps", 4)

    if args.debug:
        epochs = 3
        patience = 999

    best_mae = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []

    logger.info(f"학습 시작 (epochs={epochs}, patience={patience})")

    for epoch in range(1, epochs + 1):
        # backbone LR warmup
        if epoch <= backbone_warmup_epochs:
            ratio = epoch / backbone_warmup_epochs
            optimizer.param_groups[0]["lr"] = lr_backbone * ratio
        else:
            optimizer.param_groups[0]["lr"] = lr_backbone

        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device,
            focal_feat, focal_a, focal_b,
            grad_accum_steps=grad_accum_steps,
        )
        val_metrics = evaluate(model, val_loader, device, h_index)
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch}/{epochs} | loss={train_loss:.4f} | "
            f"MAE={val_metrics['mae']:.2f} | "
            f"feat_acc={val_metrics['feature_acc']:.4f} | "
            f"feat_top3={val_metrics['feat_top3_recall']:.4f} | "
            f"time={elapsed:.1f}s"
        )

        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        cur_mae = val_metrics["mae"]
        if cur_mae < best_mae:
            best_mae = cur_mae
            best_epoch = epoch
            patience_counter = 0
            ckpt_path = checkpoint_dir / "best_mae.pt"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "config": cfg,
            }, str(ckpt_path))
            logger.info(f"  ★ Best MAE={cur_mae:.2f} saved → {ckpt_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"  Early stopping (patience={patience})")
                break

    # 최종 결과 저장
    summary = {
        "best_mae": round(best_mae, 2),
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "config_path": args.config,
    }
    summary_path = output_dir / "train_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    history_path = output_dir / "train_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    logger.info(f"학습 완료 — Best MAE={best_mae:.2f} (epoch {best_epoch})")
    logger.info(f"  요약: {summary_path}")
    logger.info(f"  이력: {history_path}")


if __name__ == "__main__":
    main()
