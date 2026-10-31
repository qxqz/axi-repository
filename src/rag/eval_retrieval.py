"""RAG 검색 품질 평가: Leave-One-Out 방식으로 Recall@K 측정.

각 KB 엔트리를 쿼리로 사용하여 자기 자신이 top-K에 포함되는지 확인.
메타데이터 필터링 효과도 함께 측정한다.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.rag.kb_indexer import KB_PATH, build_search_text, load_kb
from src.rag.retriever import HybridRetriever


def evaluate_retrieval(
    top_ks: list = [1, 3, 5, 10],
    use_metadata_filter: bool = True,
) -> None:
    """Leave-One-Out 검색 평가.

    각 엔트리의 description을 쿼리로 사용하여
    자기 자신(type_id)이 top-K에 포함되는 비율을 측정.
    """
    retriever = HybridRetriever()
    kb = load_kb()

    hits = {k: 0 for k in top_ks}
    total = len(kb)

    # 과실비율 MAE도 측정 (top-1 기준)
    fault_errors_a = []
    fault_errors_b = []

    for i, entry in enumerate(kb):
        # 쿼리: 해당 엔트리의 feature + parsed 키워드 조합
        # (description 전체를 쓰면 치팅이므로 핵심 키워드만)
        query_parts = [entry["feature"]]
        for side in ["parsed_A", "parsed_B"]:
            p = entry[side]
            if p.get("signal"):
                query_parts.append(p["signal"])
            if p.get("action"):
                query_parts.extend(p["action"])
            if p.get("timing"):
                query_parts.extend(p["timing"])
        query = " ".join(query_parts)

        if use_metadata_filter:
            results = retriever.search(
                query=query,
                top_k=max(top_ks),
                object_type=entry["object"],
                place=entry["place"],
            )
        else:
            results = retriever.search(
                query=query,
                top_k=max(top_ks),
            )

        # Recall@K: 정답 type_id가 top-K에 있는지
        result_ids = [r["type_id"] for r in results]
        for k in top_ks:
            if entry["type_id"] in result_ids[:k]:
                hits[k] += 1

        # MAE (top-1 과실비율)
        if results:
            fault_errors_a.append(abs(results[0]["fault_A"] - entry["fault_A"]))
            fault_errors_b.append(abs(results[0]["fault_B"] - entry["fault_B"]))

        if (i + 1) % 50 == 0:
            print(f"  평가 진행: {i + 1}/{total}")

    print(f"\n{'='*50}")
    print(f"검색 평가 결과 (메타데이터 필터: {'ON' if use_metadata_filter else 'OFF'})")
    print(f"{'='*50}")
    for k in top_ks:
        recall = hits[k] / total * 100
        print(f"  Recall@{k:2d}: {hits[k]:3d}/{total} = {recall:.1f}%")

    mae_a = np.mean(fault_errors_a)
    mae_b = np.mean(fault_errors_b)
    mae_avg = (mae_a + mae_b) / 2
    print(f"\n  Top-1 MAE(A): {mae_a:.2f}")
    print(f"  Top-1 MAE(B): {mae_b:.2f}")
    print(f"  Top-1 MAE(avg): {mae_avg:.2f}")


if __name__ == "__main__":
    print("=== 메타데이터 필터 ON ===")
    evaluate_retrieval(use_metadata_filter=True)
    print("\n\n=== 메타데이터 필터 OFF ===")
    evaluate_retrieval(use_metadata_filter=False)
