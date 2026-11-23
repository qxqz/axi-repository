"""Phase 35: VLM 텍스트 임베딩 → 과실비율 회귀 (Stage 2).

Phase 33에서 추출한 VLM description을 sentence-transformer로 임베딩하고,
MLP 헤드로 과실비율(negligence_a, negligence_b)을 직접 회귀한다.

파이프라인:
    1. descriptions_{split}.jsonl 로드
    2. 텍스트 → sentence-transformer 임베딩 (사전 캐시)
    3. MLP 회귀 모델 학습 (임베딩 → [negligence_a, negligence_b])

사용법:
    python src/phase35_train_text.py \
        --train-jsonl /path/to/descriptions_training.jsonl \
        --val-jsonl /path/to/descriptions_validation.jsonl \
        --output-dir /local_datasets/cyclamen/202609/phase35 \
        --checkpoint-dir /data/cyclamen/repos/202609/outputs/checkpoints/phase35

TODO: Phase 35b — RAG 기반 유사 사례 검색 + 과실비율 가중평균 (TrafficRAG 방식)
    - Training 셋 임베딩을 vector store에 저장 (FAISS)
    - Validation 샘플 → top-K 유사 사례 검색
    - 유사 사례의 negligence 가중평균으로 예측
    - TrafficRAG 논문 MAE 5.48 목표
"""

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# VLM description에서 사용할 텍스트 필드 (Phase 33 프롬프트 기준)
TEXT_FIELDS = [
    "scene_background",
    "participants",
    "action_sequence",
    "fault_clues",
    "accident_type",
    "severity",
]

CONFIG = {
    # 임베딩 모델
    "embed_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "embed_dim": 384,  # MiniLM-L12 출력 차원
    "embed_batch_size": 128,
    # MLP 헤드
    "hidden_dims": [512, 256, 128],
    "dropout": 0.3,
    # 학습
    "epochs": 100,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "patience": 20,
    "scheduler_patience": 10,
    "scheduler_factor": 0.5,
    "scheduler_min_lr": 1e-6,
    "seed": 42,
}


def set_seed(seed: int) -> None:
    """재현성을 위한 시드 설정."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def description_to_text(desc: Dict) -> str:
    """VLM description dict를 단일 텍스트 문자열로 결합.

    Args:
        desc: VLM이 생성한 description dict.

    Returns:
        결합된 텍스트 문자열.
    """
    if desc is None or desc.get("parse_error"):
        raw = desc.get("raw_response", "") if desc else ""
        return raw if raw else ""

    parts = []
    for field in TEXT_FIELDS:
        value = desc.get(field, "")
        if value:
            parts.append(str(value))
    return " ".join(parts)


def load_jsonl(path: str) -> List[Dict]:
    """JSONL 파일 로드.

    Args:
        path: JSONL 파일 경로.

    Returns:
        각 줄의 dict 리스트.
    """
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    logger.info(f"JSONL 로드: {len(data)}개 ({path})")
    return data


def encode_texts(
    texts: List[str],
    model_name: str,
    batch_size: int = 128,
    cache_path: Optional[str] = None,
) -> np.ndarray:
    """텍스트 리스트를 sentence-transformer로 임베딩.

    캐시 파일이 존재하면 로드, 없으면 인코딩 후 저장.

    Args:
        texts: 텍스트 리스트.
        model_name: sentence-transformers 모델 이름.
        batch_size: 인코딩 배치 크기.
        cache_path: 임베딩 캐시 .npy 파일 경로 (None이면 캐시 미사용).

    Returns:
        (N, embed_dim) numpy 배열.
    """
    if cache_path and Path(cache_path).exists():
        embeddings = np.load(cache_path)
        logger.info(f"임베딩 캐시 로드: {embeddings.shape} ({cache_path})")
        return embeddings

    from sentence_transformers import SentenceTransformer

    logger.info(f"텍스트 인코딩 시작: {len(texts)}개, 모델={model_name}")
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    logger.info(f"인코딩 완료: {embeddings.shape}")

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
        logger.info(f"임베딩 캐시 저장: {cache_path}")

    return embeddings


class TextEmbedDataset(Dataset):
    """사전 인코딩된 텍스트 임베딩 + 과실비율 라벨 Dataset."""

    def __init__(
        self,
        embeddings: np.ndarray,
        negligence_a: np.ndarray,
        negligence_b: np.ndarray,
    ) -> None:
        self.embeddings = torch.from_numpy(embeddings).float()
        self.negligence_a = torch.from_numpy(negligence_a).float()
        self.negligence_b = torch.from_numpy(negligence_b).float()

    def __len__(self) -> int:
        return len(self.embeddings)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.embeddings[idx], self.negligence_a[idx], self.negligence_b[idx]


class NegligenceMLP(nn.Module):
    """텍스트 임베딩 → 과실비율 회귀 MLP.

    출력: (negligence_a, negligence_b) 각각 [0, 100] 범위.
    """

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dims: List[int] = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim

        self.backbone = nn.Sequential(*layers)
        self.head_a = nn.Linear(prev_dim, 1)
        self.head_b = nn.Linear(prev_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """순전파.

        Args:
            x: (B, input_dim) 텍스트 임베딩.

        Returns:
            (pred_a, pred_b): 각 (B,) 과실비율 예측.
        """
        h = self.backbone(x)
        pred_a = self.head_a(h).squeeze(-1).clamp(0, 100)
        pred_b = self.head_b(h).squeeze(-1).clamp(0, 100)
        return pred_a, pred_b


def prepare_data(
    jsonl_data: List[Dict],
) -> Tuple[List[str], np.ndarray, np.ndarray, List[str]]:
    """JSONL 데이터에서 텍스트, 라벨, 비디오 이름을 추출.

    parse_error가 있거나 텍스트가 비어있는 샘플은 제외.

    Args:
        jsonl_data: load_jsonl()로 로드한 데이터.

    Returns:
        (texts, negligence_a, negligence_b, video_names)
    """
    texts = []
    neg_a = []
    neg_b = []
    names = []
    skipped = 0

    for item in jsonl_data:
        desc = item.get("description", {})
        text = description_to_text(desc)
        if not text or len(text) < 10:
            skipped += 1
            continue

        texts.append(text)
        neg_a.append(float(item["negligence_rate_a"]))
        neg_b.append(float(item["negligence_rate_b"]))
        names.append(item["video_name"])

    logger.info(f"유효 샘플: {len(texts)}, 스킵: {skipped}")
    return texts, np.array(neg_a), np.array(neg_b), names


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    """1 에폭 학습.

    Returns:
        {"loss": float, "mae_a": float, "mae_b": float, "mae_avg": float}
    """
    model.train()
    total_loss = 0.0
    total_ae_a = 0.0
    total_ae_b = 0.0
    n = 0

    for emb, gt_a, gt_b in loader:
        emb = emb.to(device)
        gt_a = gt_a.to(device)
        gt_b = gt_b.to(device)

        pred_a, pred_b = model(emb)
        loss = nn.functional.mse_loss(pred_a, gt_a) + nn.functional.mse_loss(pred_b, gt_b)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = emb.size(0)
        total_loss += loss.item() * bs
        total_ae_a += (pred_a - gt_a).abs().sum().item()
        total_ae_b += (pred_b - gt_b).abs().sum().item()
        n += bs

    mae_a = total_ae_a / n
    mae_b = total_ae_b / n
    return {
        "loss": total_loss / n,
        "mae_a": mae_a,
        "mae_b": mae_b,
        "mae_avg": (mae_a + mae_b) / 2,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """평가.

    Returns:
        {"loss": float, "mae_a": float, "mae_b": float, "mae_avg": float}
    """
    model.eval()
    total_loss = 0.0
    total_ae_a = 0.0
    total_ae_b = 0.0
    n = 0

    for emb, gt_a, gt_b in loader:
        emb = emb.to(device)
        gt_a = gt_a.to(device)
        gt_b = gt_b.to(device)

        pred_a, pred_b = model(emb)
        loss = nn.functional.mse_loss(pred_a, gt_a) + nn.functional.mse_loss(pred_b, gt_b)

        bs = emb.size(0)
        total_loss += loss.item() * bs
        total_ae_a += (pred_a - gt_a).abs().sum().item()
        total_ae_b += (pred_b - gt_b).abs().sum().item()
        n += bs

    mae_a = total_ae_a / n
    mae_b = total_ae_b / n
    return {
        "loss": total_loss / n,
        "mae_a": mae_a,
        "mae_b": mae_b,
        "mae_avg": (mae_a + mae_b) / 2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 35: 텍스트 임베딩 → 과실비율 회귀")
    parser.add_argument("--train-jsonl", required=True, help="Training descriptions JSONL 경로")
    parser.add_argument("--val-jsonl", required=True, help="Validation descriptions JSONL 경로")
    parser.add_argument("--output-dir", required=True, help="출력 디렉토리 (로컬)")
    parser.add_argument("--checkpoint-dir", required=True, help="체크포인트 저장 경로 (공유 스토리지)")
    parser.add_argument("--embed-model", default=CONFIG["embed_model"], help="sentence-transformer 모델")
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    parser.add_argument("--lr", type=float, default=CONFIG["lr"])
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. 데이터 로드 ──
    train_data = load_jsonl(args.train_jsonl)
    val_data = load_jsonl(args.val_jsonl)

    train_texts, train_neg_a, train_neg_b, train_names = prepare_data(train_data)
    val_texts, val_neg_a, val_neg_b, val_names = prepare_data(val_data)

    logger.info(f"Train: {len(train_texts)}개, Val: {len(val_texts)}개")
    logger.info(f"Train neg_a 분포: mean={train_neg_a.mean():.1f}, std={train_neg_a.std():.1f}")
    logger.info(f"Train neg_b 분포: mean={train_neg_b.mean():.1f}, std={train_neg_b.std():.1f}")

    # ── 2. 텍스트 임베딩 ──
    train_cache = str(output_dir / "embeddings_train.npy")
    val_cache = str(output_dir / "embeddings_val.npy")

    train_emb = encode_texts(train_texts, args.embed_model, CONFIG["embed_batch_size"], train_cache)
    val_emb = encode_texts(val_texts, args.embed_model, CONFIG["embed_batch_size"], val_cache)

    embed_dim = train_emb.shape[1]
    logger.info(f"임베딩 차원: {embed_dim}")

    # ── 3. Dataset / DataLoader ──
    train_ds = TextEmbedDataset(train_emb, train_neg_a, train_neg_b)
    val_ds = TextEmbedDataset(val_emb, val_neg_a, val_neg_b)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=2, pin_memory=True, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=2, pin_memory=True,
    )

    # ── 4. 모델 ──
    model = NegligenceMLP(
        input_dim=embed_dim,
        hidden_dims=CONFIG["hidden_dims"],
        dropout=CONFIG["dropout"],
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    logger.info(f"모델 파라미터: {param_count:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=CONFIG["weight_decay"],
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min",
        patience=CONFIG["scheduler_patience"],
        factor=CONFIG["scheduler_factor"],
        min_lr=CONFIG["scheduler_min_lr"],
    )

    # ── 5. 학습 루프 ──
    best_mae = float("inf")
    patience_counter = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)
        elapsed = time.time() - t0

        scheduler.step(val_metrics["mae_avg"])
        current_lr = optimizer.param_groups[0]["lr"]

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "lr": current_lr,
            "time": elapsed,
        }
        history.append(record)

        improved = ""
        if val_metrics["mae_avg"] < best_mae:
            best_mae = val_metrics["mae_avg"]
            patience_counter = 0
            improved = " ★"
            # 체크포인트 저장
            ckpt_path = ckpt_dir / "best.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_mae": best_mae,
                "config": CONFIG,
                "embed_model": args.embed_model,
                "embed_dim": embed_dim,
            }, ckpt_path)
        else:
            patience_counter += 1

        logger.info(
            f"[Epoch {epoch:03d}] "
            f"train_mae={train_metrics['mae_avg']:.2f} "
            f"val_mae={val_metrics['mae_avg']:.2f} "
            f"(a={val_metrics['mae_a']:.2f} b={val_metrics['mae_b']:.2f}) "
            f"lr={current_lr:.1e} "
            f"{elapsed:.1f}s{improved}"
        )

        if patience_counter >= CONFIG["patience"]:
            logger.info(f"Early stopping at epoch {epoch} (patience={CONFIG['patience']})")
            break

    # ── 6. 결과 저장 ──
    result = {
        "best_mae": best_mae,
        "best_epoch": min(history, key=lambda x: x["val"]["mae_avg"])["epoch"],
        "total_epochs": len(history),
        "train_samples": len(train_texts),
        "val_samples": len(val_texts),
        "embed_model": args.embed_model,
        "embed_dim": embed_dim,
        "config": CONFIG,
        "history": history,
    }

    result_path = ckpt_dir / "phase35_result.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info(f"결과 저장: {result_path}")

    # 로컬 출력에도 복사
    local_result_path = output_dir / "phase35_result.json"
    with open(local_result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    logger.info(f"최종 결과: best_val_mae={best_mae:.2f}")
    logger.info("완료!")


if __name__ == "__main__":
    main()
