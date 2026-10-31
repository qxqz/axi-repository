"""Knowledge Base 인덱서: BM25 + Dense(FAISS) 듀얼 인덱스 구축.

configs/knowledge_base.json의 434개 사고 유형을
BM25 텍스트 인덱스와 FAISS dense 벡터 인덱스로 변환한다.
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# 기본 경로
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
KB_PATH = REPO_ROOT / "configs" / "knowledge_base.json"
INDEX_DIR = REPO_ROOT / "configs" / "rag_index"


def load_kb(kb_path: Path = KB_PATH) -> List[Dict]:
    """knowledge_base.json 로드."""
    with open(kb_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_search_text(entry: Dict) -> str:
    """검색용 텍스트 생성. BM25와 Dense 임베딩 모두에 사용."""
    parts = [
        entry["object"],
        entry["place"],
        entry["feature"],
    ]

    # parsed 필드에서 핵심 키워드 추출
    for side in ["parsed_A", "parsed_B"]:
        p = entry[side]
        if p.get("signal"):
            parts.append(p["signal"])
        if p.get("action"):
            parts.extend(p["action"])
        if p.get("position"):
            parts.extend(p["position"])
        if p.get("timing"):
            parts.extend(p["timing"])
        if p.get("road_condition"):
            parts.extend(p["road_condition"])
        if p.get("special"):
            parts.extend(p["special"])

    # description도 추가 (자연어 문맥)
    parts.append(entry["description"])

    return " ".join(parts)


def build_bm25_index(
    kb: List[Dict],
) -> tuple[BM25Okapi, List[str]]:
    """BM25 인덱스 구축. 한국어는 공백 토크나이징으로 충분."""
    corpus = [build_search_text(e) for e in kb]
    tokenized = [doc.split() for doc in corpus]
    bm25 = BM25Okapi(tokenized)
    return bm25, corpus


def build_dense_index(
    kb: List[Dict],
    model_name: str = "jhgan/ko-sroberta-multitask",
) -> tuple[faiss.IndexFlatIP, np.ndarray, SentenceTransformer]:
    """FAISS dense 인덱스 구축. 한국어 sentence-transformers 모델 사용."""
    model = SentenceTransformer(model_name)
    corpus = [build_search_text(e) for e in kb]
    embeddings = model.encode(corpus, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    # Inner Product (cosine similarity, 이미 L2 normalize됨)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    return index, embeddings, model


def build_and_save(
    kb_path: Path = KB_PATH,
    index_dir: Path = INDEX_DIR,
    model_name: str = "jhgan/ko-sroberta-multitask",
) -> None:
    """전체 인덱스 빌드 후 저장."""
    index_dir.mkdir(parents=True, exist_ok=True)

    kb = load_kb(kb_path)
    print(f"KB 로드: {len(kb)}건")

    # BM25
    print("BM25 인덱스 구축 중...")
    bm25, corpus = build_bm25_index(kb)
    with open(index_dir / "bm25.pkl", "wb") as f:
        pickle.dump({"bm25": bm25, "corpus": corpus}, f)
    print(f"BM25 저장 완료: {index_dir / 'bm25.pkl'}")

    # Dense
    print(f"Dense 인덱스 구축 중 (model={model_name})...")
    faiss_index, embeddings, model = build_dense_index(kb, model_name)
    faiss.write_index(faiss_index, str(index_dir / "faiss.index"))
    np.save(index_dir / "embeddings.npy", embeddings)
    print(f"Dense 저장 완료: {index_dir / 'faiss.index'}")

    # 메타데이터 (type_id, object, place 매핑)
    meta = []
    for e in kb:
        meta.append({
            "type_id": e["type_id"],
            "object": e["object"],
            "place": e["place"],
            "feature": e["feature"],
            "fault_A": e["fault_A"],
            "fault_B": e["fault_B"],
        })
    with open(index_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"메타데이터 저장 완료: {index_dir / 'metadata.json'}")

    print("인덱스 빌드 완료!")


if __name__ == "__main__":
    build_and_save()
