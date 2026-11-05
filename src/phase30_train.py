"""Phase 30: SlowFast + Ego-Compensated Trajectory Encoder 학습.

Phase 25 (MAE=19.84) 대비 변경점:
    - raw pixel bbox 대신 ego motion 보정된 bbox trajectory 사용
    - 사전 추출된 .npy 캐시 로드 (phase30_preprocess.py로 생성)
    - Transformer 기반 trajectory encoder로 업그레이드 (1D-CNN → self-attention)

사용법:
    python src/phase30_train.py \
        --traj_cache /local_datasets/cyclamen/202609/ego_traj_cache_Training.npy
"""

import argparse
import json
import logging
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_loader import load_dataset
from src.data.video_dataset_v2 import (
    _read_frames,
    _sample_frame_indices,
    filter_valid_samples_v2,
)
from src.models.focal_loss import FocalLoss
from src.models.slowfast_classifier import (
    SlowFastHierarchicalClassifier,
    build_hierarchy_index,
)
from src.models.trajectory_encoder import TRAJ_CHANNELS, TRAJ_T

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


CONFIG = {
    "dataset_root": "/data/cyclamen/repos/blackbox-analysis/data/"
                    "095.교통사고_영상_데이터/01.데이터",
    "mapping_path": "configs/mapping.json",
    "hierarchy_path": "configs/hierarchy.json",
    "output_dir": "/local_datasets/cyclamen/202609/output",
    "checkpoint_dir": "/data/cyclamen/repos/202609/outputs/checkpoints/phase30_car",
    "eval_json": "/data/cyclamen/repos/202609/outputs/phase30_car_eval.json",
    "history_json": "/data/cyclamen/repos/202609/outputs/phase30_car_history.json",
    "object_id": 0,
    # Phase 14 best checkpoint에서 warm-start
    "resume_ckpt": "/data/cyclamen/repos/202609/outputs/checkpoints/phase14_car/best_mae.pt",
    # 모델
    "t_slow": 8,
    "t_fast": 32,
    "slow_size": 224,
    "fast_size": 96,
    "group_embed_dim": 32,
    "feature_embed_dim": 64,
    "dropout": 0.3,
    "traj_seq_dim": TRAJ_CHANNELS,  # 17
    # 학습
    "epochs": 60,
    "freeze_epochs": 5,
    "backbone_warmup_epochs": 3,
    "batch_size": 2,
    "grad_accum_steps": 4,
    "lr_head": 3e-4,
    "lr_backbone": 1e-5,
    "lr_traj": 1e-3,
    "weight_decay": 1e-4,
    "val_ratio": 0.2,
    "num_workers": 2,
    "patience": 15,
    "gt_hard_prob": 1.0,
    "focal_gamma": 2.0,
    "focal_alpha_cap": 100,
    "scheduler_patience": 7,
    "scheduler_factor": 0.5,
    "scheduler_min_lr": 1e-6,
    "loss_w_feature": 1.0,
    "loss_w_a": 1.0,
    "loss_w_b": 1.0,
    "loss_w_soft_mae_max": 0.1,
    "soft_mae_min_feat_acc": 0.65,
    "seed": 42,
}


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _stratified_split(
    items: List[Dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """인덱스 기반 stratified split (trajectory 캐시 인덱싱용)."""
    from collections import defaultdict
    rng = np.random.RandomState(seed)
    group_indices: Dict[int, List[int]] = defaultdict(list)
    for i, item in enumerate(items):
        group_indices[item["group_id"]].append(i)
    train_idx, val_idx = [], []
    for gid, idxs in group_indices.items():
        idxs = list(idxs)
        rng.shuffle(idxs)
        n_val = max(1, int(len(idxs) * val_ratio))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    return train_idx, val_idx


def build_focal_loss_from_items(
    items: List[Dict],
    num_classes: int,
    gamma: float = 2.0,
    alpha_cap: int = 100,
    id_key: str = "feature_id",
) -> FocalLoss:
    counts = Counter(item[id_key] for item in items)
    alpha = torch.ones(num_classes, dtype=torch.float32)
    for cid in range(num_classes):
        cnt = min(counts.get(cid, 1), alpha_cap)
        alpha[cid] = alpha_cap / cnt
    alpha = alpha / alpha.mean()
    return FocalLoss(gamma=gamma, alpha=alpha)


def compute_sample_weights_v3(items: List[Dict]) -> List[float]:
    group_counts = Counter(item["group_id"] for item in items)
    return [1.0 / group_counts[item["group_id"]] for item in items]


def get_soft_mae_weight(val_feat_acc: float, cfg: Dict) -> float:
    min_acc = cfg["soft_mae_min_feat_acc"]
    max_w = cfg["loss_w_soft_mae_max"]
    if val_feat_acc < min_acc:
        return 0.0
    ramp = min(1.0, (val_feat_acc - min_acc) / (0.80 - min_acc))
    return max_w * ramp


def sample_conditioning_mode(gt_hard_prob: float) -> str:
    if random.random() < gt_hard_prob:
        return "gt_hard"
    return "topk_sample"


# ── Dataset (ego-compensated trajectory 캐시 사용) ──────────────────────────

class VideoEgoTrajDataset(Dataset):
    """Phase 30용 Dataset. 사전 추출된 ego-compensated trajectory 캐시를 사용한다.

    __getitem__ 반환:
        (slow_frames, fast_frames, group_id, feature_id, a_progress_id,
         b_progress_id, negligence_a, negligence_b, traj_seq)
    """

    def __init__(
        self,
        items: List[Dict],
        traj_cache: np.ndarray,
        indices: List[int],
        t_slow: int = 8,
        t_fast: int = 32,
        slow_size: int = 224,
        fast_size: int = 96,
        late_bias: float = 0.7,
        augment: bool = False,
    ) -> None:
        self.items = items
        self.traj_cache = traj_cache
        self.indices = indices  # 전체 캐시에서의 인덱스
        self.t_slow = t_slow
        self.t_fast = t_fast
        self.slow_size = slow_size
        self.fast_size = fast_size
        self.late_bias = late_bias
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple:
        import cv2
        item = self.items[idx]
        video_path = str(item["sample"].video_path)

        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            total_frames = max(total_frames, 1)

            slow_indices = _sample_frame_indices(total_frames, self.t_slow, self.late_bias)
            fast_indices = _sample_frame_indices(total_frames, self.t_fast, self.late_bias)

            slow_arr = _read_frames(video_path, slow_indices, self.slow_size, self.augment)
            fast_arr = _read_frames(video_path, fast_indices, self.fast_size, self.augment)

            slow_t = torch.from_numpy(slow_arr).permute(0, 3, 1, 2).float()
            fast_t = torch.from_numpy(fast_arr).permute(0, 3, 1, 2).float()
        except Exception:
            slow_t = torch.zeros(self.t_slow, 3, self.slow_size, self.slow_size)
            fast_t = torch.zeros(self.t_fast, 3, self.fast_size, self.fast_size)

        # 캐시에서 trajectory 로드
        cache_idx = self.indices[idx]
        traj_seq = torch.from_numpy(self.traj_cache[cache_idx]).float()  # (T, 17)

        return (
            slow_t,
            fast_t,
            item["group_id"],
            item["feature_id"],
            item["a_progress_id"],
            item["b_progress_id"],
            item["negligence_a"],
            item["negligence_b"],
            traj_seq,
        )


# ── Phase 25에서 가져온 evaluate / train_one_epoch ────────────────────────────
# 완전히 동일 (traj_seq 사용)

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    hierarchy_index: Dict,
) -> Dict:
    model.eval()
    leaf_to_neg = hierarchy_index["leaf_to_negligence"]

    mae_list = []
    feat_correct = a_correct = b_correct = 0
    a_oracle_correct = b_oracle_correct = 0
    within_10 = within_20 = 0
    total = 0
    feat_topk = {1: 0, 3: 0, 5: 0}
    neg_coverage_10 = 0

    with torch.no_grad():
        for batch in loader:
            (slow_f, fast_f, grp_ids, feat_ids, a_ids, b_ids,
             neg_a, neg_b, traj_seq) = batch

            slow_f = slow_f.to(device)
            fast_f = fast_f.to(device)
            grp_ids = grp_ids.to(device)
            feat_ids_dev = feat_ids.to(device)
            traj_seq_dev = traj_seq.to(device)

            out = model(
                slow_f, fast_f, grp_ids,
                conditioning_mode="soft",
                traj_seq=traj_seq_dev,
            )

            logits_feat = out["logits_feature"]
            logits_a = out["logits_a"]
            logits_b = out["logits_b"]

            feat_pred = logits_feat.argmax(dim=1).cpu()
            a_pred = logits_a.argmax(dim=1).cpu()
            b_pred = logits_b.argmax(dim=1).cpu()

            B = slow_f.size(0)

            for k in feat_topk:
                topk_preds = logits_feat.cpu().topk(
                    min(k, logits_feat.size(1)), dim=1
                ).indices
                match = (topk_preds == feat_ids.unsqueeze(1)).any(dim=1)
                feat_topk[k] += match.sum().item()

            feat_top3 = logits_feat.cpu().topk(min(3, logits_feat.size(1)), dim=1).indices
            a_top3 = logits_a.cpu().topk(min(3, logits_a.size(1)), dim=1).indices
            b_top3 = logits_b.cpu().topk(min(3, logits_b.size(1)), dim=1).indices

            for i in range(B):
                gt_neg_a = neg_a[i].item()
                covered = False
                for fk in feat_top3[i]:
                    for ak in a_top3[i]:
                        for bk in b_top3[i]:
                            neg = leaf_to_neg.get((fk.item(), ak.item(), bk.item()))
                            if neg and abs(neg[0] - gt_neg_a) <= 10:
                                covered = True
                                break
                        if covered:
                            break
                    if covered:
                        break
                if covered:
                    neg_coverage_10 += 1

            for i in range(B):
                fp = feat_pred[i].item()
                ap = a_pred[i].item()
                bp = b_pred[i].item()
                neg = leaf_to_neg.get((fp, ap, bp))
                pred_neg_a = neg[0] if neg else 50
                gt_neg_a = neg_a[i].item()
                err = abs(pred_neg_a - gt_neg_a)
                mae_list.append(err)
                if err <= 10:
                    within_10 += 1
                if err <= 20:
                    within_20 += 1
                if fp == feat_ids[i].item():
                    feat_correct += 1
                if ap == a_ids[i].item():
                    a_correct += 1
                if bp == b_ids[i].item():
                    b_correct += 1

            total += B

            # Oracle 평가
            out_oracle = model(
                slow_f, fast_f, grp_ids,
                feature_ids=feat_ids_dev,
                conditioning_mode="gt_hard",
                traj_seq=traj_seq_dev,
            )
            a_oracle_pred = out_oracle["logits_a"].argmax(dim=1).cpu()
            b_oracle_pred = out_oracle["logits_b"].argmax(dim=1).cpu()
            a_oracle_correct += (a_oracle_pred == a_ids).sum().item()
            b_oracle_correct += (b_oracle_pred == b_ids).sum().item()

    if total == 0:
        return {}

    return {
        "mae": float(np.mean(mae_list)),
        "feature_acc": feat_correct / total,
        "a_acc": a_correct / total,
        "b_acc": b_correct / total,
        "a_acc_oracle": a_oracle_correct / total,
        "b_acc_oracle": b_oracle_correct / total,
        "within_10": within_10 / total,
        "within_20": within_20 / total,
        "feat_top1_recall": feat_topk[1] / total,
        "feat_top3_recall": feat_topk[3] / total,
        "feat_top5_recall": feat_topk[5] / total,
        "neg_coverage_10_top3": neg_coverage_10 / total,
        "n_samples": total,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: Dict,
    epoch: int,
    focal_feat: FocalLoss,
    focal_a: FocalLoss,
    focal_b: FocalLoss,
    w_soft: float,
) -> float:
    model.train()

    w_feat = cfg["loss_w_feature"]
    w_a = cfg["loss_w_a"]
    w_b = cfg["loss_w_b"]
    grad_accum = cfg["grad_accum_steps"]
    gt_hard_prob = cfg["gt_hard_prob"]

    total_loss = 0.0
    n_batches = 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        (slow_f, fast_f, grp_ids, feat_ids, a_ids, b_ids,
         neg_a, neg_b, traj_seq) = batch

        slow_f = slow_f.to(device)
        fast_f = fast_f.to(device)
        grp_ids = grp_ids.to(device)
        feat_ids_dev = feat_ids.to(device)
        a_ids_dev = a_ids.to(device)
        b_ids_dev = b_ids.to(device)
        neg_a_dev = neg_a.float().to(device)
        traj_seq_dev = traj_seq.to(device)

        mode = sample_conditioning_mode(gt_hard_prob)

        out = model(
            slow_f, fast_f, grp_ids,
            feature_ids=feat_ids_dev,
            conditioning_mode=mode,
            traj_seq=traj_seq_dev,
        )

        valid_feat = feat_ids_dev != -1
        valid_a = a_ids_dev != -1
        valid_b = b_ids_dev != -1

        loss_feat = (
            focal_feat(out["logits_feature_raw"][valid_feat], feat_ids_dev[valid_feat])
            if valid_feat.any()
            else torch.tensor(0.0, device=device)
        )
        loss_a = (
            focal_a(out["logits_a_raw"][valid_a], a_ids_dev[valid_a])
            if valid_a.any()
            else torch.tensor(0.0, device=device)
        )
        loss_b = (
            focal_b(out["logits_b_raw"][valid_b], b_ids_dev[valid_b])
            if valid_b.any()
            else torch.tensor(0.0, device=device)
        )

        if torch.isnan(loss_feat) or torch.isnan(loss_a) or torch.isnan(loss_b):
            logger.error(f"NaN detected step={step}")
            optimizer.zero_grad()
            continue

        # Soft MAE
        loss_soft = torch.tensor(0.0, device=device)
        if w_soft > 0 and hasattr(model, "neg_a_table") and model.neg_a_table is not None:
            feat_probs = out["feat_probs"]
            a_probs = out["a_probs"]
            table = model.neg_a_table
            valid_mask = (table > 0).float()
            masked_table = table * valid_mask
            expected_neg_row = feat_probs @ masked_table
            expected_neg_a = (expected_neg_row * a_probs).sum(dim=1)
            if not torch.isnan(expected_neg_a).any():
                loss_soft = F.l1_loss(expected_neg_a, neg_a_dev)

        loss = (
            w_feat * loss_feat + w_a * loss_a + w_b * loss_b
            + w_soft * loss_soft
        ) / grad_accum
        loss.backward()

        total_loss += loss.item() * grad_accum
        n_batches += 1

        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        if (step + 1) % 500 == 0:
            avg = total_loss / n_batches
            logger.info(
                f"  Epoch {epoch} [{step+1}/{len(loader)}] "
                f"loss={avg:.4f} soft_mae={loss_soft.item():.4f}"
            )

    return total_loss / max(n_batches, 1)


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 30: SlowFast + Ego-Compensated Trajectory")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--split", default="Training", choices=["Training", "Validation"])
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--traj_cache", required=True,
                        help="ego-compensated trajectory 캐시 .npy 경로")
    args = parser.parse_args()

    set_seed(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    cfg = CONFIG.copy()
    if args.resume:
        cfg["resume_ckpt"] = args.resume
    if args.debug:
        cfg["epochs"] = 3
        cfg["patience"] = 999
        logger.info("디버그 모드")

    Path(cfg["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)

    # 매핑/계층 로드
    logger.info("[Step 1] mapping/hierarchy 로드")
    with open(cfg["mapping_path"], encoding="utf-8") as f:
        mapping = json.load(f)
    with open(cfg["hierarchy_path"], encoding="utf-8") as f:
        hierarchy = json.load(f)
    h_index = build_hierarchy_index(hierarchy, mapping)
    logger.info(
        f"  그룹: {h_index['num_groups']} | feature: {h_index['num_features']} | "
        f"a: {h_index['num_a_progress']} | b: {h_index['num_b_progress']}"
    )

    # 데이터셋 로드
    logger.info("[Step 2] 데이터셋 로드")
    samples = load_dataset(cfg["dataset_root"], split=args.split, cache=True)
    logger.info(f"  총 샘플: {len(samples)}")
    if args.debug:
        samples = samples[:200]

    logger.info("[Step 3] 유효 샘플 필터링")
    items = filter_valid_samples_v2(samples, h_index, object_id=cfg.get("object_id"))
    logger.info(f"  유효 샘플: {len(items)}")
    if args.debug:
        items = items[:100]
    if len(items) == 0:
        logger.error("유효 샘플이 없습니다.")
        return

    # Trajectory 캐시 로드
    logger.info("[Step 3.5] Ego-compensated trajectory 캐시 로드")
    traj_cache = np.load(args.traj_cache)
    logger.info(f"  캐시 shape: {traj_cache.shape}")
    if traj_cache.shape[0] != len(items):
        logger.error(
            f"캐시 크기({traj_cache.shape[0]})와 "
            f"유효 샘플 수({len(items)}) 불일치!"
        )
        return

    # Train/Val 분할 (인덱스 기반)
    logger.info("[Step 4] Train/Val 분할")
    train_indices, val_indices = _stratified_split(
        items, val_ratio=cfg["val_ratio"], seed=cfg["seed"]
    )
    train_items = [items[i] for i in train_indices]
    val_items = [items[i] for i in val_indices]
    logger.info(f"  Train: {len(train_items)}, Val: {len(val_items)}")

    # DataLoader
    logger.info("[Step 5] DataLoader 구성")
    train_ds = VideoEgoTrajDataset(
        train_items, traj_cache, train_indices,
        t_slow=cfg["t_slow"], t_fast=cfg["t_fast"],
        slow_size=cfg["slow_size"], fast_size=cfg["fast_size"],
        late_bias=0.7, augment=True,
    )
    val_ds = VideoEgoTrajDataset(
        val_items, traj_cache, val_indices,
        t_slow=cfg["t_slow"], t_fast=cfg["t_fast"],
        slow_size=cfg["slow_size"], fast_size=cfg["fast_size"],
        late_bias=0.7, augment=False,
    )

    weights = compute_sample_weights_v3(train_items)
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], sampler=sampler,
        num_workers=cfg["num_workers"], pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"], shuffle=False,
        num_workers=cfg["num_workers"], pin_memory=True,
    )

    # FocalLoss
    focal_feat = build_focal_loss_from_items(
        train_items, h_index["num_features"],
        gamma=cfg["focal_gamma"], alpha_cap=cfg["focal_alpha_cap"],
        id_key="feature_id",
    ).to(device)
    focal_a = build_focal_loss_from_items(
        train_items, h_index["num_a_progress"],
        gamma=cfg["focal_gamma"], alpha_cap=cfg["focal_alpha_cap"],
        id_key="a_progress_id",
    ).to(device)
    focal_b = build_focal_loss_from_items(
        train_items, h_index["num_b_progress"],
        gamma=cfg["focal_gamma"], alpha_cap=cfg["focal_alpha_cap"],
        id_key="b_progress_id",
    ).to(device)

    # 모델
    logger.info("[Step 6] 모델 초기화 (ego-compensated traj, traj_seq_dim=17)")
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
        traj_seq_dim=cfg["traj_seq_dim"],
    ).to(device)

    # Warm-start (Phase 14 checkpoint)
    resume_path = cfg.get("resume_ckpt")
    if resume_path and Path(resume_path).exists():
        logger.info(f"  warm-start: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        ckpt_state = ckpt["model_state"]
        model_state = model.state_dict()

        loaded, skipped = 0, 0
        for key in ckpt_state:
            if key not in model_state:
                skipped += 1
                continue
            if ckpt_state[key].shape != model_state[key].shape:
                ckpt_shape = ckpt_state[key].shape
                model_shape = model_state[key].shape
                if len(ckpt_shape) == 2 and len(model_shape) == 2:
                    min_out = min(ckpt_shape[0], model_shape[0])
                    min_in = min(ckpt_shape[1], model_shape[1])
                    model_state[key][:min_out, :min_in] = ckpt_state[key][:min_out, :min_in]
                    logger.info(f"  부분 복사: {key} {ckpt_shape} → {model_shape}")
                else:
                    logger.warning(f"  shape 불일치 skip: {key} {ckpt_shape} vs {model_shape}")
                    skipped += 1
                    continue
                loaded += 1
            else:
                model_state[key] = ckpt_state[key]
                loaded += 1

        model.load_state_dict(model_state)
        logger.info(
            f"  ✓ warm-start 완료: {loaded}개 로드, {skipped}개 skip "
            f"(saved epoch={ckpt.get('epoch', '?')})"
        )
    else:
        logger.warning(f"  체크포인트 없음: {resume_path} — cold start")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  파라미터: {total_params:,} (학습: {trainable_params:,})")

    # Optimizer & Scheduler
    model.freeze_backbone()

    head_params = (
        list(model.head_a.parameters()) +
        list(model.head_b.parameters()) +
        list(model.head_c.parameters()) +
        list(model.group_embed.parameters()) +
        list(model.feature_embed.parameters()) +
        list(model.head_neg.parameters())
    )
    traj_params = list(model.traj_encoder.parameters()) if model.traj_encoder else []
    backbone_params = (
        list(model.slow_pathway.parameters()) +
        list(model.fast_pathway.parameters())
    )

    param_groups = [
        {"params": backbone_params, "lr": 0.0},
        {"params": head_params, "lr": cfg["lr_head"]},
    ]
    if traj_params:
        param_groups.append({"params": traj_params, "lr": cfg["lr_traj"]})

    optimizer = torch.optim.Adam(param_groups, weight_decay=cfg["weight_decay"])

    scheduler = ReduceLROnPlateau(
        optimizer, mode="min",
        patience=cfg["scheduler_patience"],
        factor=cfg["scheduler_factor"],
        min_lr=cfg["scheduler_min_lr"],
    )

    # 학습 루프
    logger.info("[Step 7] 학습 시작")
    prev_feat_acc = 0.0
    best_mae = float("inf")
    best_top3_recall = 0.0
    best_feat_acc = 0.0
    best_neg_cov10 = 0.0
    best_epoch = 0
    patience_counter = 0
    history = []
    ckpt_dir = Path(cfg["checkpoint_dir"])

    def update_backbone_lr(epoch: int) -> None:
        freeze_ep = cfg["freeze_epochs"]
        warmup_ep = cfg["backbone_warmup_epochs"]
        warmup_end = freeze_ep + warmup_ep
        if epoch <= freeze_ep:
            optimizer.param_groups[0]["lr"] = 0.0
        elif epoch == freeze_ep + 1:
            model.unfreeze_backbone()
            ratio = 1 / warmup_ep
            optimizer.param_groups[0]["lr"] = cfg["lr_backbone"] * ratio
        elif epoch <= warmup_end:
            ratio = (epoch - freeze_ep) / warmup_ep
            optimizer.param_groups[0]["lr"] = cfg["lr_backbone"] * ratio
        else:
            current = optimizer.param_groups[0]["lr"]
            if current == 0.0:
                optimizer.param_groups[0]["lr"] = cfg["lr_backbone"]

    def _save_ckpt(filename: str, tag: str, epoch: int, metric_val: float) -> None:
        path = ckpt_dir / filename
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "val_metrics": val_metrics,
            "config": cfg,
        }, str(path))
        logger.info(f"  ✓ [{tag}] best 저장 → {filename} ({metric_val:.4f})")

    for epoch in range(1, cfg["epochs"] + 1):
        update_backbone_lr(epoch)
        backbone_lr = optimizer.param_groups[0]["lr"]
        head_lr = optimizer.param_groups[1]["lr"]
        traj_lr = optimizer.param_groups[2]["lr"] if len(optimizer.param_groups) > 2 else 0
        logger.info(
            f"\nEpoch {epoch}/{cfg['epochs']} | backbone lr: {backbone_lr:.2e} "
            f"| head lr: {head_lr:.2e} | traj lr: {traj_lr:.2e}"
        )

        w_soft = get_soft_mae_weight(prev_feat_acc, cfg)
        if w_soft > 0:
            logger.info(f"  [Curriculum] soft_mae w={w_soft:.3f}")

        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device, cfg, epoch,
            focal_feat, focal_a, focal_b, w_soft,
        )
        val_metrics = evaluate(model, val_loader, device, h_index)
        elapsed = time.time() - t0

        prev_feat_acc = val_metrics.get("feature_acc", 0.0)

        logger.info(
            f"Epoch {epoch}/{cfg['epochs']} | loss={train_loss:.4f} | "
            f"MAE={val_metrics['mae']:.2f} | "
            f"feat_acc={val_metrics['feature_acc']:.4f} | "
            f"a_acc={val_metrics['a_acc']:.4f} (oracle={val_metrics['a_acc_oracle']:.4f}) | "
            f"b_acc={val_metrics['b_acc']:.4f} (oracle={val_metrics['b_acc_oracle']:.4f}) | "
            f"feat_top3={val_metrics['feat_top3_recall']:.4f} | "
            f"neg_cov10={val_metrics['neg_coverage_10_top3']:.4f} | "
            f"time={elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch, "train_loss": train_loss, **val_metrics,
            "head_lr": head_lr, "backbone_lr": backbone_lr,
        })

        warmup_end = cfg["freeze_epochs"] + cfg["backbone_warmup_epochs"]
        if epoch > warmup_end:
            scheduler.step(val_metrics["mae"])

        saved_any = False

        if val_metrics["feat_top3_recall"] > best_top3_recall:
            best_top3_recall = val_metrics["feat_top3_recall"]
            best_epoch = epoch
            _save_ckpt("best_feat_top3.pt", "feat_top3", epoch, best_top3_recall)
            saved_any = True

        if val_metrics["neg_coverage_10_top3"] > best_neg_cov10:
            best_neg_cov10 = val_metrics["neg_coverage_10_top3"]
            _save_ckpt("best_neg_cov10.pt", "neg_cov10", epoch, best_neg_cov10)
            saved_any = True

        if val_metrics["mae"] < best_mae:
            best_mae = val_metrics["mae"]
            _save_ckpt("best_mae.pt", "MAE", epoch, best_mae)
            saved_any = True

        if val_metrics["feature_acc"] > best_feat_acc:
            best_feat_acc = val_metrics["feature_acc"]
            _save_ckpt("best_feat_acc.pt", "feat_acc", epoch, best_feat_acc)
            saved_any = True

        if saved_any:
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg["patience"]:
                logger.info(f"  Early stopping (patience={cfg['patience']})")
                break

    # 최종 평가
    logger.info("[Step 8] 최종 평가")
    best_ckpt_path = ckpt_dir / "best_mae.pt"
    if best_ckpt_path.exists():
        ckpt = torch.load(str(best_ckpt_path), map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        logger.info(f"  best_mae.pt 로드 (epoch={ckpt.get('epoch', '?')})")

    final_metrics = evaluate(model, val_loader, device, h_index)
    final_metrics["best_epoch"] = best_epoch
    final_metrics["phase14_baseline_mae"] = 19.82
    final_metrics["phase25_baseline_mae"] = 19.84

    print("\n" + "=" * 70)
    print("=== Phase 30 최종 평가 결과 (Ego-Compensated Trajectory) ===")
    print(f"  MAE:                    {final_metrics['mae']:.4f}  "
          f"(Phase14={19.82:.2f}, Phase25={19.84:.2f})")
    print(f"  Feature 정확도:         {final_metrics['feature_acc']:.4f}")
    print(f"  A 정확도:               {final_metrics['a_acc']:.4f}  "
          f"[oracle={final_metrics['a_acc_oracle']:.4f}]")
    print(f"  B 정확도:               {final_metrics['b_acc']:.4f}  "
          f"[oracle={final_metrics['b_acc_oracle']:.4f}]")
    print(f"  Feature Top-3 Recall:   {final_metrics['feat_top3_recall']:.4f}")
    print(f"  Neg ±10 Coverage(top3): {final_metrics['neg_coverage_10_top3']:.4f}")
    print(f"  ±10 이내:               {final_metrics['within_10']:.4f}")
    print(f"  ±20 이내:               {final_metrics['within_20']:.4f}")
    print("=" * 70)

    with open(cfg["eval_json"], "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2, ensure_ascii=False)
    with open(cfg["history_json"], "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    logger.info(f"✓ 결과: {cfg['eval_json']}")


if __name__ == "__main__":
    main()
