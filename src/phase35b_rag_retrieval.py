"""Phase 35b: RAG 기반 유사 사례 검색 → 과실비율 예측.

Training 셋의 VLM description 임베딩을 FAISS vector store에 색인하고,
Validation 샘플에 대해 top-K 유사 사례를 검색, 유사도 가중평균으로 과실비율을 예측한다.

TrafficRAG (2606.01737) 참고 — Dense retrieval + 가중평균 방식.

파이프라인:
    1. descriptions_{split}.jsonl 로드
    2. 텍스트 → sentence-transformer 임베딩
    3. Training 임베딩 → FAISS inner product index
    4. Validation 샘플 → top-K 검색 → 유사도 가중평균 예측
    5. K, 임베딩 모델 등 하이퍼파라미터 sweep

사용법:
    python src/phase35b_rag_retrieval.py \
        --train-jsonl /path/to/descriptions_training.jsonl \
        --val-jsonl /path/to/descriptions_validation.jsonl \
        --output-dir /local_datasets/cyclamen/202609/phase35b \
        --checkpoint-dir /data/cyclamen/repos/202609/outputs/checkpoints/phase35b
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Phase 33 프롬프트 기준 텍스트 필드
TEXT_FIELDS = [
    "scene_background",
    "participants",
    "action_sequence",
    "fault_clues",
    "accident_type",
    "severity",
]

# 실험할 임베딩 모델 목록
EMBED_MODELS = {
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "bge-m3": "BAAI/bge-m3",
    "e5-large": "intfloat/multilingual-e5-large",
}

# K 값 sweep 범위
K_VALUES = [1, 3, 5, 7, 10, 15, 20, 30, 50]

# 가중 방식
WEIGHT_MODES = ["uniform", "similarity", "similarity_sq"]


def description_to_text(desc: Dict) -> str:
    """VLM description dict → 단일 텍스트 문자열."""
    if desc is None or desc.get("parse_error"):
        raw = desc.get("raw_response", "") if desc else ""
        return raw if raw else ""

    parts = []
    for field in TEXT_FIELDS:
        value = desc.get(field, "")
        if value:
            parts.append(str(value))
    return " ".join(parts)


def description_to_text_fielded(desc: Dict) -> str:
    """필드 이름을 포함한 구조화 텍스트 (더 풍부한 임베딩 기대).

    예: "배경: 도심 도로 | 참여자: 승용차 2대 | 사고: 추돌"
    """
    if desc is None or desc.get("parse_error"):
        raw = desc.get("raw_response", "") if desc else ""
        return raw if raw else ""

    field_names = {
        "scene_background": "배경",
        "participants": "참여자",
        "action_sequence": "사고경위",
        "fault_clues": "과실단서",
        "accident_type": "사고유형",
        "severity": "심각도",
    }

    parts = []
    for field in TEXT_FIELDS:
        value = desc.get(field, "")
        if value:
            label = field_names.get(field, field)
            parts.append(f"{label}: {value}")
    return " | ".join(parts)


def load_jsonl(path: str) -> List[Dict]:
    """JSONL 파일 로드."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    logger.info(f"JSONL 로드: {len(data)}개 ({path})")
    return data


def prepare_data(
    jsonl_data: List[Dict],
    fielded: bool = False,
) -> Tuple[List[str], np.ndarray, np.ndarray, List[str]]:
    """JSONL 데이터에서 텍스트, 라벨, 비디오 이름 추출.

    Args:
        jsonl_data: JSONL 로드 결과.
        fielded: True면 필드 이름 포함 텍스트 사용.

    Returns:
        (texts, negligence_a, negligence_b, video_names)
    """
    text_fn = description_to_text_fielded if fielded else description_to_text
    texts, neg_a, neg_b, names = [], [], [], []
    skipped = 0

    for item in jsonl_data:
        desc = item.get("description", {})
        text = text_fn(desc)
        if not text or len(text) < 10:
            skipped += 1
            continue

        texts.append(text)
        neg_a.append(float(item["negligence_rate_a"]))
        neg_b.append(float(item["negligence_rate_b"]))
        names.append(item["video_name"])

    logger.info(f"유효 샘플: {len(texts)}, 스킵: {skipped}")
    return texts, np.array(neg_a), np.array(neg_b), names


def encode_texts(
    texts: List[str],
    model_name: str,
    batch_size: int = 64,
    cache_path: Optional[str] = None,
) -> np.ndarray:
    """텍스트 → sentence-transformer 임베딩 (캐시 지원).

    Args:
        texts: 텍스트 리스트.
        model_name: HF 모델 이름.
        batch_size: 인코딩 배치 크기.
        cache_path: .npy 캐시 경로.

    Returns:
        (N, embed_dim) numpy 배열, L2 정규화됨.
    """
    if cache_path and Path(cache_path).exists():
        embeddings = np.load(cache_path)
        logger.info(f"임베딩 캐시 로드: {embeddings.shape} ({cache_path})")
        return embeddings

    from sentence_transformers import SentenceTransformer

    logger.info(f"인코딩 시작: {len(texts)}개, 모델={model_name}")
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2 정규화 → cosine sim = inner product
    )
    logger.info(f"인코딩 완료: {embeddings.shape}")

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
        logger.info(f"임베딩 캐시 저장: {cache_path}")

    return embeddings


def build_faiss_index(embeddings: np.ndarray) -> "faiss.IndexFlatIP":
    """FAISS inner product 인덱스 구축 (정규화 임베딩이므로 cosine similarity).

    Args:
        embeddings: (N, D) L2-정규화된 임베딩.

    Returns:
        FAISS IndexFlatIP.
    """
    import faiss

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    logger.info(f"FAISS 인덱스 구축: {index.ntotal}개, dim={dim}")
    return index


def rag_predict(
    index: "faiss.IndexFlatIP",
    query_embeddings: np.ndarray,
    train_neg_a: np.ndarray,
    train_neg_b: np.ndarray,
    k: int,
    weight_mode: str = "similarity",
) -> Tuple[np.ndarray, np.ndarray]:
    """RAG 검색 + 가중평균 예측.

    Args:
        index: FAISS 인덱스 (training 셋).
        query_embeddings: (M, D) validation 임베딩.
        train_neg_a: (N,) training 과실비율 A.
        train_neg_b: (N,) training 과실비율 B.
        k: 검색할 이웃 수.
        weight_mode: "uniform" | "similarity" | "similarity_sq"

    Returns:
        (pred_a, pred_b): 각 (M,) 예측 과실비율.
    """
    similarities, indices = index.search(query_embeddings.astype(np.float32), k)
    # similarities: (M, K), indices: (M, K)

    # 유사도 기반 가중치 계산
    if weight_mode == "uniform":
        weights = np.ones_like(similarities)
    elif weight_mode == "similarity":
        # cosine sim은 [-1, 1] 범위, clamp to [0, 1]
        weights = np.maximum(similarities, 0.0)
    elif weight_mode == "similarity_sq":
        weights = np.maximum(similarities, 0.0) ** 2
    else:
        raise ValueError(f"Unknown weight_mode: {weight_mode}")

    # 가중치 정규화 (행별)
    weight_sums = weights.sum(axis=1, keepdims=True)
    weight_sums = np.maximum(weight_sums, 1e-8)  # 0 방지
    weights_norm = weights / weight_sums

    # 가중평균 예측
    neighbor_a = train_neg_a[indices]  # (M, K)
    neighbor_b = train_neg_b[indices]  # (M, K)

    pred_a = (weights_norm * neighbor_a).sum(axis=1)
    pred_b = (weights_norm * neighbor_b).sum(axis=1)

    return pred_a, pred_b


def compute_mae(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    gt_a: np.ndarray,
    gt_b: np.ndarray,
) -> Dict[str, float]:
    """MAE 계산.

    Returns:
        {"mae_a": float, "mae_b": float, "mae_avg": float}
    """
    mae_a = np.abs(pred_a - gt_a).mean()
    mae_b = np.abs(pred_b - gt_b).mean()
    return {
        "mae_a": float(mae_a),
        "mae_b": float(mae_b),
        "mae_avg": float((mae_a + mae_b) / 2),
    }


def run_sweep(
    train_emb: np.ndarray,
    val_emb: np.ndarray,
    train_neg_a: np.ndarray,
    train_neg_b: np.ndarray,
    val_neg_a: np.ndarray,
    val_neg_b: np.ndarray,
    model_key: str,
    text_mode: str,
) -> List[Dict]:
    """K × weight_mode sweep 실행.

    Returns:
        결과 리스트 (각각 model, text_mode, k, weight_mode, mae 포함).
    """
    index = build_faiss_index(train_emb)
    results = []

    for k in K_VALUES:
        for wm in WEIGHT_MODES:
            pred_a, pred_b = rag_predict(
                index, val_emb, train_neg_a, train_neg_b, k, wm,
            )
            metrics = compute_mae(pred_a, pred_b, val_neg_a, val_neg_b)

            result = {
                "model": model_key,
                "text_mode": text_mode,
                "k": k,
                "weight_mode": wm,
                **metrics,
            }
            results.append(result)
            logger.info(
                f"  [{model_key}|{text_mode}] K={k:2d} {wm:14s} → "
                f"MAE={metrics['mae_avg']:.2f} (a={metrics['mae_a']:.2f} b={metrics['mae_b']:.2f})"
            )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 35b: RAG 유사 사례 검색")
    parser.add_argument("--train-jsonl", required=True, help="Training JSONL 경로")
    parser.add_argument("--val-jsonl", required=True, help="Validation JSONL 경로")
    parser.add_argument("--output-dir", required=True, help="출력 디렉토리 (로컬)")
    parser.add_argument("--checkpoint-dir", required=True, help="결과 저장 경로 (공유 스토리지)")
    parser.add_argument(
        "--models", nargs="+", default=["minilm"],
        choices=list(EMBED_MODELS.keys()),
        help="실험할 임베딩 모델 목록 (기본: minilm)",
    )
    parser.add_argument(
        "--text-modes", nargs="+", default=["plain", "fielded"],
        choices=["plain", "fielded"],
        help="텍스트 변환 방식 (기본: plain + fielded)",
    )
    parser.add_argument("--embed-batch-size", type=int, default=64)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── 데이터 로드 ──
    train_data = load_jsonl(args.train_jsonl)
    val_data = load_jsonl(args.val_jsonl)

    all_results = []
    best_overall = {"mae_avg": float("inf")}

    for text_mode in args.text_modes:
        fielded = (text_mode == "fielded")
        logger.info(f"\n{'='*60}")
        logger.info(f"텍스트 모드: {text_mode}")
        logger.info(f"{'='*60}")

        train_texts, train_neg_a, train_neg_b, _ = prepare_data(train_data, fielded=fielded)
        val_texts, val_neg_a, val_neg_b, val_names = prepare_data(val_data, fielded=fielded)

        for model_key in args.models:
            model_name = EMBED_MODELS[model_key]
            logger.info(f"\n── 모델: {model_key} ({model_name}) ──")

            # 캐시 경로: 모델 + 텍스트 모드별 분리
            cache_prefix = output_dir / f"{model_key}_{text_mode}"
            train_cache = str(cache_prefix) + "_train.npy"
            val_cache = str(cache_prefix) + "_val.npy"

            t0 = time.time()
            train_emb = encode_texts(
                train_texts, model_name, args.embed_batch_size, train_cache,
            )
            val_emb = encode_texts(
                val_texts, model_name, args.embed_batch_size, val_cache,
            )
            encode_time = time.time() - t0
            logger.info(f"인코딩 소요: {encode_time:.1f}s")

            # K × weight sweep
            results = run_sweep(
                train_emb, val_emb,
                train_neg_a, train_neg_b,
                val_neg_a, val_neg_b,
                model_key, text_mode,
            )
            all_results.extend(results)

            # 현재 모델에서 최고 성능
            best_local = min(results, key=lambda x: x["mae_avg"])
            logger.info(
                f"  → Best: K={best_local['k']} {best_local['weight_mode']} "
                f"MAE={best_local['mae_avg']:.2f}"
            )

            if best_local["mae_avg"] < best_overall["mae_avg"]:
                best_overall = best_local.copy()

    # ── 결과 정리 ──
    logger.info(f"\n{'='*60}")
    logger.info("전체 Sweep 결과 (MAE 기준 상위 10)")
    logger.info(f"{'='*60}")

    sorted_results = sorted(all_results, key=lambda x: x["mae_avg"])
    for i, r in enumerate(sorted_results[:10]):
        logger.info(
            f"  #{i+1}: [{r['model']}|{r['text_mode']}] K={r['k']:2d} "
            f"{r['weight_mode']:14s} MAE={r['mae_avg']:.2f} "
            f"(a={r['mae_a']:.2f} b={r['mae_b']:.2f})"
        )

    # ── 상세 예측 저장 (best 설정) ──
    logger.info(f"\nBest 설정으로 상세 예측 저장...")
    best_text_mode = best_overall["text_mode"]
    best_model_key = best_overall["model"]
    best_model_name = EMBED_MODELS[best_model_key]

    # 임베딩 캐시 로드
    cache_prefix = output_dir / f"{best_model_key}_{best_text_mode}"
    train_emb = np.load(str(cache_prefix) + "_train.npy")
    val_emb = np.load(str(cache_prefix) + "_val.npy")

    # 라벨 재로드
    fielded = (best_text_mode == "fielded")
    _, train_neg_a, train_neg_b, train_names = prepare_data(train_data, fielded=fielded)
    _, val_neg_a, val_neg_b, val_names = prepare_data(val_data, fielded=fielded)

    index = build_faiss_index(train_emb)

    import faiss
    best_k = best_overall["k"]
    best_wm = best_overall["weight_mode"]
    pred_a, pred_b = rag_predict(
        index, val_emb, train_neg_a, train_neg_b, best_k, best_wm,
    )

    # 샘플별 예측 저장
    predictions = []
    for i in range(len(val_names)):
        predictions.append({
            "video_name": val_names[i],
            "gt_a": float(val_neg_a[i]),
            "gt_b": float(val_neg_b[i]),
            "pred_a": float(pred_a[i]),
            "pred_b": float(pred_b[i]),
            "error_a": float(abs(pred_a[i] - val_neg_a[i])),
            "error_b": float(abs(pred_b[i] - val_neg_b[i])),
        })

    # ── 결과 JSON 저장 ──
    final_result = {
        "best_config": best_overall,
        "all_results": all_results,
        "predictions": predictions,
        "stats": {
            "train_samples": len(train_neg_a),
            "val_samples": len(val_neg_a),
            "models_tested": args.models,
            "text_modes_tested": args.text_modes,
            "k_values": K_VALUES,
            "weight_modes": WEIGHT_MODES,
        },
    }

    for save_dir in [ckpt_dir, output_dir]:
        result_path = save_dir / "phase35b_result.json"
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(final_result, f, ensure_ascii=False, indent=2)
        logger.info(f"결과 저장: {result_path}")

    logger.info(f"\n최종 Best: MAE={best_overall['mae_avg']:.2f}")
    logger.info(f"  모델={best_overall['model']}, 텍스트={best_overall['text_mode']}, "
                f"K={best_overall['k']}, 가중={best_overall['weight_mode']}")
    logger.info("완료!")


if __name__ == "__main__":
    main()
