"""Hybrid Retriever: BM25 + Dense 검색 + 메타데이터 필터링.

Stage 1 예측(object, place)으로 후보를 좁힌 후,
BM25(키워드) + Dense(의미) 점수를 가중합으로 결합하여 최종 순위를 산출한다.
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
INDEX_DIR = REPO_ROOT / "configs" / "rag_index"
KB_PATH = REPO_ROOT / "configs" / "knowledge_base.json"


class HybridRetriever:
    """BM25 + Dense 하이브리드 검색기."""

    def __init__(
        self,
        index_dir: Path = INDEX_DIR,
        kb_path: Path = KB_PATH,
        dense_model_name: str = "jhgan/ko-sroberta-multitask",
        bm25_weight: float = 0.4,
        dense_weight: float = 0.6,
    ):
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

        # KB 원본 로드
        with open(kb_path, "r", encoding="utf-8") as f:
            self.kb = json.load(f)

        # BM25 로드
        with open(index_dir / "bm25.pkl", "rb") as f:
            bm25_data = pickle.load(f)
        self.bm25: BM25Okapi = bm25_data["bm25"]
        self.corpus: List[str] = bm25_data["corpus"]

        # Dense 로드
        self.faiss_index = faiss.read_index(str(index_dir / "faiss.index"))
        self.embeddings = np.load(index_dir / "embeddings.npy")
        self.dense_model = SentenceTransformer(dense_model_name)

        # 메타데이터 로드
        with open(index_dir / "metadata.json", "r", encoding="utf-8") as f:
            self.metadata: List[Dict] = json.load(f)

    def _filter_by_metadata(
        self,
        object_type: Optional[str] = None,
        place: Optional[str] = None,
    ) -> List[int]:
        """Stage 1 예측으로 후보 인덱스 필터링."""
        indices = list(range(len(self.metadata)))

        if object_type:
            indices = [i for i in indices if self.metadata[i]["object"] == object_type]
        if place:
            indices = [i for i in indices if self.metadata[i]["place"] == place]

        return indices

    def search(
        self,
        query: str,
        top_k: int = 5,
        object_type: Optional[str] = None,
        place: Optional[str] = None,
    ) -> List[Dict]:
        """하이브리드 검색 수행.

        Args:
            query: 검색 쿼리 (예: "직진 좌회전 녹색신호 교차로")
            top_k: 반환할 결과 수
            object_type: Stage 1 object 예측 (예: "차대차")
            place: Stage 1 place 예측 (예: "교차로")

        Returns:
            상위 K개 결과 리스트. 각 항목은 KB entry + score.
        """
        # 1. 메타데이터 필터
        candidate_ids = self._filter_by_metadata(object_type, place)
        if not candidate_ids:
            # 필터 결과 없으면 전체 검색
            candidate_ids = list(range(len(self.kb)))

        # 2. BM25 점수
        query_tokens = query.split()
        bm25_scores_all = self.bm25.get_scores(query_tokens)
        bm25_scores = np.array([bm25_scores_all[i] for i in candidate_ids])
        # Min-max 정규화
        if bm25_scores.max() > bm25_scores.min():
            bm25_scores = (bm25_scores - bm25_scores.min()) / (
                bm25_scores.max() - bm25_scores.min()
            )
        else:
            bm25_scores = np.zeros_like(bm25_scores)

        # 3. Dense 점수
        query_emb = self.dense_model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        # 후보만 추출하여 검색
        candidate_embs = self.embeddings[candidate_ids]
        dense_scores = (candidate_embs @ query_emb.T).flatten()
        # Min-max 정규화
        if dense_scores.max() > dense_scores.min():
            dense_scores = (dense_scores - dense_scores.min()) / (
                dense_scores.max() - dense_scores.min()
            )
        else:
            dense_scores = np.zeros_like(dense_scores)

        # 4. 가중합
        hybrid_scores = (
            self.bm25_weight * bm25_scores + self.dense_weight * dense_scores
        )

        # 5. 상위 K개
        top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            kb_idx = candidate_ids[idx]
            entry = self.kb[kb_idx].copy()
            entry["score"] = float(hybrid_scores[idx])
            entry["bm25_score"] = float(bm25_scores[idx])
            entry["dense_score"] = float(dense_scores[idx])
            results.append(entry)

        return results

    def search_from_predictions(
        self,
        object_pred: str,
        place_pred: str,
        feature_preds: List[str],
        top_k: int = 5,
    ) -> List[Dict]:
        """Stage 1 모델 예측 결과로부터 검색 쿼리 생성 후 검색.

        Args:
            object_pred: object 예측 (예: "차대차")
            place_pred: place 예측 (예: "교차로")
            feature_preds: feature top-K 예측 리스트 (예: ["직진vs좌회전", "직진vs직진"])
            top_k: 반환할 결과 수

        Returns:
            상위 K개 결과 리스트.
        """
        # feature 예측들을 쿼리로 결합
        query = f"{object_pred} {place_pred} {' '.join(feature_preds)}"
        return self.search(
            query=query,
            top_k=top_k,
            object_type=object_pred,
            place=place_pred,
        )
