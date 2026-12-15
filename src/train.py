"""통합 학습 스크립트 — YAML config 기반.

Stage 1 (mode: full):   backbone + 계층 헤드 전체 학습 (Phase 14 재현)
Stage 2 (mode: head_neg): backbone freeze → head_neg 14-class만 학습 (Phase 20 재현)

사용법:
    python src/train.py --config configs/phase14_slowfast.yaml
    python src/train.py --config configs/phase20_head_neg.yaml
    python src/train.py --config configs/phase14_slowfast.yaml --debug
"""

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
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

# head_neg 14-class 과실비율 bin
NEG_BINS = [0, 10, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]
NEG_TO_BIN = {v: i for i, v in enumerate(NEG_BINS)}


def neg_a_to_bin_idx(neg_a: int) -> int:
    """neg_a 값을 가장 가까운 bin index로 변환."""
    if neg_a in NEG_TO_BIN:
        return NEG_TO_BIN[neg_a]
    diffs = [abs(neg_a - b) for b in NEG_BINS]
    return diffs.index(min(diffs))


def bin_idx_to_neg_a(idx: int) -> int:
    """bin index를 neg_a 값으로 변환."""
    return NEG_BINS[idx]


def load_config(config_path: str) -> dict:
    """YAML config 파일 로드."""
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(
    h_index: Dict,
    model_cfg: Dict,
    device: torch.device,
) -> SlowFastHierarchicalClassifier:
    """SlowFastHierarchicalClassifier 초기화."""
    return SlowFastHierarchicalClassifier(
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


def load_checkpoint(
    model: nn.Module,
    path: str,
    device: torch.device,
) -> None:
    """checkpoint에서 가중치 로드."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    if missing:
        logger.warning(f"  missing keys: {missing[:5]}")
    logger.info(f"  가중치 로드 완료 (epoch={ckpt.get('epoch', '?')})")


def prepare_data(
    cfg: Dict,
    h_index: Dict,
    seed: int,
    debug: bool = False,
):
    """데이터 로드 → 필터링 → split → DataLoader 생성."""
    data_root = cfg["dataset"]["root"]
    split = cfg["dataset"].get("split", "Training")

    logger.info(f"데이터 로드: {split}")
    samples = load_dataset(data_root, split=split, cache=True)
    logger.info(f"  총 샘플: {len(samples)}")

    if debug:
        samples = samples[:200]

    object_id = cfg.get("object_id", 0)
    items = filter_valid_samples_v2(samples, h_index, object_id=object_id)
    logger.info(f"  유효 샘플 (차대차): {len(items)}")

    if debug:
        items = items[:100]

    if len(items) == 0:
        raise ValueError("유효 샘플이 없습니다.")

    val_ratio = cfg["training"].get("val_ratio", 0.2)
    split_key = cfg["training"].get("split_key", "group_id")
    train_items, val_items = stratified_split(
        items, val_ratio=val_ratio, seed=seed, key=split_key,
    )
    logger.info(f"  Train: {len(train_items)}, Val: {len(val_items)}")

    model_cfg = cfg["model"]
    train_ds = VideoHierarchicalDataset(
        train_items,
        t_slow=model_cfg.get("t_slow", 8),
        t_fast=model_cfg.get("t_fast", 32),
        slow_size=model_cfg.get("slow_size", 224),
        fast_size=model_cfg.get("fast_size", 96),
        late_bias=0.7,
        augment=True,
    )
    val_ds = VideoHierarchicalDataset(
        val_items,
        t_slow=model_cfg.get("t_slow", 8),
        t_fast=model_cfg.get("t_fast", 32),
        slow_size=model_cfg.get("slow_size", 224),
        fast_size=model_cfg.get("fast_size", 96),
        late_bias=0.7,
        augment=False,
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
    return train_items, val_items, train_loader, val_loader


# ── Stage 1: 전체 학습 (Phase 14 재현) ──────────────────────────────────────


def train_full(
    cfg: Dict,
    model: SlowFastHierarchicalClassifier,
    h_index: Dict,
    train_items: List[Dict],
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    checkpoint_dir: Path,
    output_dir: Path,
    debug: bool = False,
) -> None:
    """backbone + 모든 head 학습."""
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

    epochs = cfg["training"].get("epochs", 40)
    patience = cfg["training"].get("patience", 10)
    grad_accum_steps = cfg["training"].get("grad_accum_steps", 4)
    if debug:
        epochs, patience = 3, 999

    best_mae = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []

    logger.info(f"[full] 학습 시작 (epochs={epochs})")

    for epoch in range(1, epochs + 1):
        if epoch <= backbone_warmup_epochs:
            optimizer.param_groups[0]["lr"] = lr_backbone * (epoch / backbone_warmup_epochs)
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
            best_mae, best_epoch, patience_counter = cur_mae, epoch, 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "config": cfg,
            }, str(checkpoint_dir / "best_mae.pt"))
            logger.info(f"  ★ Best MAE={cur_mae:.2f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"  Early stopping (patience={patience})")
                break

    _save_summary(output_dir, best_mae, best_epoch, history, cfg)


# ── Stage 2: head_neg 학습 (Phase 20 재현) ──────────────────────────────────


def train_head_neg(
    cfg: Dict,
    model: SlowFastHierarchicalClassifier,
    h_index: Dict,
    train_items: List[Dict],
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    checkpoint_dir: Path,
    output_dir: Path,
    debug: bool = False,
) -> None:
    """backbone + 기존 head freeze → head_neg(14-class) 직접 분류만 학습."""
    # 전체 freeze
    for param in model.parameters():
        param.requires_grad = False
    # head_neg만 학습 가능
    for param in model.head_neg.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  파라미터: 전체 {total_params:,} | 학습 가능 {trainable:,} (head_neg)")

    # Class weight (불균형 보정)
    bin_counts = Counter(neg_a_to_bin_idx(item["negligence_a"]) for item in train_items)
    total_train = len(train_items)
    class_weights = torch.zeros(len(NEG_BINS), device=device)
    for bin_idx, count in bin_counts.items():
        class_weights[bin_idx] = total_train / (len(NEG_BINS) * max(count, 1))
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    lr = cfg["training"].get("lr_head", 1e-3)
    weight_decay = cfg["training"].get("weight_decay", 1e-4)
    optimizer = torch.optim.Adam(
        model.head_neg.parameters(), lr=lr, weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5, min_lr=1e-6,
    )

    epochs = cfg["training"].get("epochs", 30)
    patience = cfg["training"].get("patience", 10)
    if debug:
        epochs, patience = 3, 999

    best_mae = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []
    leaf_to_neg = h_index["leaf_to_negligence"]

    logger.info(f"[head_neg] 학습 시작 (epochs={epochs})")

    for epoch in range(1, epochs + 1):
        model.train()
        # head_neg 외 모듈은 eval (dropout 등 비활성화)
        model.slow_pathway.eval()
        model.fast_pathway.eval()
        model.head_a.eval()
        model.head_b.eval()
        model.head_c.eval()

        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0
        neg_errors: List[float] = []

        for batch in train_loader:
            slow_f, fast_f, grp_ids, feat_ids, a_ids, b_ids, neg_a, neg_b = batch
            slow_f = slow_f.to(device)
            fast_f = fast_f.to(device)
            grp_ids = grp_ids.to(device)

            bin_labels = torch.tensor(
                [neg_a_to_bin_idx(na.item()) for na in neg_a],
                dtype=torch.long, device=device,
            )

            with torch.no_grad():
                visual = model.encode_visual(slow_f, fast_f)
                g_emb = model.group_embed(grp_ids)

            head_in = torch.cat([visual, g_emb], dim=1)
            logits_neg = model.head_neg(head_in)
            loss = criterion(logits_neg, bin_labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * neg_a.size(0)
            pred = logits_neg.argmax(dim=1)
            epoch_correct += (pred == bin_labels).sum().item()
            epoch_total += neg_a.size(0)

        train_loss = epoch_loss / epoch_total
        train_acc = epoch_correct / epoch_total

        # Validation — head_neg MAE 측정
        model.eval()
        val_neg_errors: List[float] = []
        val_lookup_errors: List[float] = []
        with torch.no_grad():
            for batch in val_loader:
                slow_f, fast_f, grp_ids, feat_ids, a_ids, b_ids, neg_a, neg_b = batch
                slow_f = slow_f.to(device)
                fast_f = fast_f.to(device)
                grp_ids = grp_ids.to(device)

                out = model(slow_f, fast_f, grp_ids, conditioning_mode="soft")
                logits_neg = out["logits_neg"]
                pred_bin = logits_neg.argmax(dim=1).cpu()

                for i in range(neg_a.size(0)):
                    gt_na = neg_a[i].item()
                    pred_na = bin_idx_to_neg_a(pred_bin[i].item())
                    val_neg_errors.append(abs(pred_na - gt_na))

                    # 3단 lookup (비교용)
                    fid = out["logits_feature"][i].argmax().item()
                    aid = out["logits_a"][i].argmax().item()
                    bid = out["logits_b"][i].argmax().item()
                    lookup_neg = leaf_to_neg.get((fid, aid, bid))
                    lookup_na = lookup_neg[0] if lookup_neg else 50
                    val_lookup_errors.append(abs(lookup_na - gt_na))

        mae_direct = float(np.mean(val_neg_errors))
        mae_lookup = float(np.mean(val_lookup_errors))

        scheduler.step(mae_direct)
        current_lr = optimizer.param_groups[0]["lr"]

        logger.info(
            f"Epoch {epoch}/{epochs} | loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"MAE_direct={mae_direct:.2f} MAE_lookup={mae_lookup:.2f} | "
            f"lr={current_lr:.1e}"
        )
        history.append({
            "epoch": epoch, "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "mae_direct": round(mae_direct, 2),
            "mae_lookup": round(mae_lookup, 2),
        })

        if mae_direct < best_mae:
            best_mae, best_epoch, patience_counter = mae_direct, epoch, 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_mae_direct": mae_direct,
                "val_mae_lookup": mae_lookup,
            }, str(checkpoint_dir / "best_mae.pt"))
            logger.info(f"  ★ Best MAE={mae_direct:.2f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"  Early stopping (patience={patience})")
                break

    _save_summary(output_dir, best_mae, best_epoch, history, cfg)


# ── 공통 유틸 ────────────────────────────────────────────────────────────────


def _save_summary(
    output_dir: Path,
    best_mae: float,
    best_epoch: int,
    history: list,
    cfg: dict,
) -> None:
    summary = {
        "best_mae": round(best_mae, 2),
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "mode": cfg["training"].get("mode", "full"),
    }
    with open(output_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(output_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    logger.info(f"학습 완료 — Best MAE={best_mae:.2f} (epoch {best_epoch})")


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

    # 매핑/계층 로드
    with open(cfg["config_refs"]["mapping"], encoding="utf-8") as f:
        mapping = json.load(f)
    with open(cfg["config_refs"]["hierarchy"], encoding="utf-8") as f:
        hierarchy = json.load(f)
    h_index = build_hierarchy_index(hierarchy, mapping)

    checkpoint_dir = Path(cfg["output"]["checkpoint_dir"])
    output_dir = Path(cfg["output"]["result_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 데이터 준비
    train_items, val_items, train_loader, val_loader = prepare_data(
        cfg, h_index, seed, debug=args.debug,
    )

    # 모델 초기화
    model = build_model(h_index, cfg["model"], device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"모델 파라미터: {total_params:,}")

    # Warm-start
    resume_path = cfg.get("resume_checkpoint")
    if resume_path and Path(resume_path).exists():
        logger.info(f"warm-start: {resume_path}")
        load_checkpoint(model, resume_path, device)
    elif resume_path:
        logger.warning(f"checkpoint 없음: {resume_path}")

    # 학습 모드 분기
    mode = cfg["training"].get("mode", "full")
    if mode == "head_neg":
        if not resume_path:
            logger.error("head_neg 모드는 resume_checkpoint 필수")
            return
        train_head_neg(
            cfg, model, h_index, train_items,
            train_loader, val_loader, device,
            checkpoint_dir, output_dir, debug=args.debug,
        )
    else:
        train_full(
            cfg, model, h_index, train_items,
            train_loader, val_loader, device,
            checkpoint_dir, output_dir, debug=args.debug,
        )


if __name__ == "__main__":
    main()
