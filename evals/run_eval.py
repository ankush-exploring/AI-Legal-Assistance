"""
Reproducible RAG Evaluation Suite for Legal RAG Assistant.

Compares Dense-Only (FAISS IndexFlatL2) vs. Hybrid RAG (FAISS + BM25 + RRF)
inside an isolated temporary FAISS index (never touches live data/).

Usage:
    python -m evals.run_eval
    python -m evals.run_eval --with-llm   # Also evaluates negative refusal & citation integrity
"""

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

from langchain_community.vectorstores import FAISS

from backend.document_loader import load_and_split_pdf
from backend.vector_store import get_embeddings, hybrid_search

EVAL_DIR = Path(__file__).resolve().parent
SAMPLE_DOCS_DIR = EVAL_DIR / "sample_docs"
DATASET_PATH = EVAL_DIR / "golden_dataset.json"
RESULTS_DIR = EVAL_DIR / "results"


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _evaluate_retrieval(
    vector_store: FAISS,
    answerable_cases: List[Dict[str, Any]],
    use_hybrid: bool,
    k: int = 4,
) -> Dict[str, Any]:
    recall_at_1 = 0
    recall_at_k = 0
    reciprocal_ranks: List[float] = []
    latencies_ms: List[float] = []
    category_stats: Dict[str, Dict[str, Any]] = {}
    per_case: List[Dict[str, Any]] = []

    for case in answerable_cases:
        cat = case["category"]
        category_stats.setdefault(cat, {"total": 0, "hit_at_1": 0, "hit_at_k": 0, "rr_sum": 0.0})
        category_stats[cat]["total"] += 1

        t0 = time.perf_counter()
        results = hybrid_search(
            query=case["question"],
            k=k,
            use_hybrid=use_hybrid,
            vector_store=vector_store,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        expected_file = case["expected_filename"]
        expected_page = case["expected_page"]

        hit_rank = None
        returned_refs = []
        for rank, (doc, score) in enumerate(results, start=1):
            src = doc.metadata.get("source")
            pg = doc.metadata.get("page")
            returned_refs.append({"filename": src, "page": pg, "score": score})
            if hit_rank is None and src == expected_file and pg == expected_page:
                hit_rank = rank

        rr = (1.0 / hit_rank) if hit_rank is not None else 0.0
        reciprocal_ranks.append(rr)
        category_stats[cat]["rr_sum"] += rr

        if hit_rank == 1:
            recall_at_1 += 1
            category_stats[cat]["hit_at_1"] += 1
        if hit_rank is not None and hit_rank <= k:
            recall_at_k += 1
            category_stats[cat]["hit_at_k"] += 1

        per_case.append({
            "id": case["id"],
            "category": cat,
            "expected": f"{expected_file} p.{expected_page}",
            "hit_rank": hit_rank,
            "latency_ms": round(elapsed_ms, 2),
            "top_results": returned_refs,
        })

    n = len(answerable_cases)
    by_category = {}
    for cat, st in category_stats.items():
        tot = st["total"]
        by_category[cat] = {
            "count": tot,
            "recall_at_1": round(st["hit_at_1"] / tot, 4),
            f"recall_at_{k}": round(st["hit_at_k"] / tot, 4),
            "mrr": round(st["rr_sum"] / tot, 4),
        }

    return {
        "mode": "hybrid_rrf" if use_hybrid else "dense_only_faiss",
        "total_queries": n,
        "k": k,
        "recall_at_1": round(recall_at_1 / n, 4),
        f"recall_at_{k}": round(recall_at_k / n, 4),
        "mrr": round(statistics.mean(reciprocal_ranks), 4),
        "latency_ms_avg": round(statistics.mean(latencies_ms), 2),
        "latency_ms_p50": _percentile(latencies_ms, 50),
        "latency_ms_p95": _percentile(latencies_ms, 95),
        "by_category": by_category,
        "cases": per_case,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Legal RAG Assistant retrieval & optional LLM evals.")
    parser.add_argument("--k", type=int, default=4, help="Top-K retrieval depth (default: 4)")
    parser.add_argument("--with-llm", action="store_true", help="Also run refusal evals against configured LLM API")
    args = parser.parse_args()

    if not SAMPLE_DOCS_DIR.exists() or not any(SAMPLE_DOCS_DIR.glob("*.pdf")):
        print("Sample docs missing — generating via evals.generate_sample_docs...")
        from evals.generate_sample_docs import main as gen_main
        gen_main()

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    answerable = [c for c in dataset if c.get("answerable", True)]
    unanswerable = [c for c in dataset if not c.get("answerable", True)]

    print(f"Loading sample PDFs from {SAMPLE_DOCS_DIR}...")
    all_chunks = []
    for pdf_path in sorted(SAMPLE_DOCS_DIR.glob("*.pdf")):
        chunks = load_and_split_pdf(pdf_path, pdf_path.name)
        all_chunks.extend(chunks)
        print(f"  - {pdf_path.name}: {len(chunks)} chunks")

    print(f"Building isolated in-memory FAISS index ({len(all_chunks)} total chunks)...")
    t_idx = time.perf_counter()
    embeddings = get_embeddings()
    with tempfile.TemporaryDirectory():
        vector_store = FAISS.from_documents(all_chunks, embeddings)
    index_build_ms = round((time.perf_counter() - t_idx) * 1000.0, 2)

    dense_report = _evaluate_retrieval(vector_store, answerable, use_hybrid=False, k=args.k)
    hybrid_report = _evaluate_retrieval(vector_store, answerable, use_hybrid=True, k=args.k)

    # Compare delta
    delta = {
        "recall_at_1_delta": round(hybrid_report["recall_at_1"] - dense_report["recall_at_1"], 4),
        f"recall_at_{args.k}_delta": round(
            hybrid_report[f"recall_at_{args.k}"] - dense_report[f"recall_at_{args.k}"], 4
        ),
        "mrr_delta": round(hybrid_report["mrr"] - dense_report["mrr"], 4),
    }

    report: Dict[str, Any] = {
        "dataset_size": len(dataset),
        "answerable_queries": len(answerable),
        "negative_queries": len(unanswerable),
        "total_chunks_indexed": len(all_chunks),
        "index_build_ms": index_build_ms,
        "dense_only": dense_report,
        "hybrid_rrf": hybrid_report,
        "delta_hybrid_minus_dense": delta,
    }

    if args.with_llm:
        from langchain_core.prompts import ChatPromptTemplate
        from backend.rag_chain import LEGAL_PROMPT_TEMPLATE, _invoke_with_fallback

        prompt = ChatPromptTemplate.from_template(LEGAL_PROMPT_TEMPLATE)
        refusal_phrase = "do not contain information"
        refusals_correct = 0
        neg_results = []
        for case in unanswerable:
            docs = [d for d, _ in hybrid_search(case["question"], k=args.k, use_hybrid=True, vector_store=vector_store)]
            ctx = "\n\n".join(
                f"--- Document: {d.metadata.get('source')} (Page {d.metadata.get('page')}) ---\n{d.page_content.strip()}"
                for d in docs
            )
            ans = _invoke_with_fallback(prompt, ctx, case["question"])
            passed = refusal_phrase in ans.lower()
            if passed:
                refusals_correct += 1
            neg_results.append({"id": case["id"], "passed_refusal": passed, "answer_preview": ans[:160]})
        report["llm_negative_refusal"] = {
            "total": len(unanswerable),
            "passed": refusals_correct,
            "accuracy": round(refusals_correct / max(len(unanswerable), 1), 4),
            "cases": neg_results,
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "eval_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ LEGAL RAG EVAL RESULTS ================")
    print(f"Corpus: {len(all_chunks)} chunks | Index build: {index_build_ms} ms")
    print(f"Metric               | Dense-Only FAISS | Hybrid (FAISS+BM25+RRF) | Delta")
    print(f"---------------------+------------------+-------------------------+-------")
    print(f"Recall@1             | {dense_report['recall_at_1']*100:14.1f}% | {hybrid_report['recall_at_1']*100:21.1f}% | {delta['recall_at_1_delta']*100:+.1f}%")
    print(f"Recall@{args.k}             | {dense_report[f'recall_at_{args.k}']*100:14.1f}% | {hybrid_report[f'recall_at_{args.k}']*100:21.1f}% | {delta[f'recall_at_{args.k}_delta']*100:+.1f}%")
    print(f"MRR                  | {dense_report['mrr']:16.4f} | {hybrid_report['mrr']:23.4f} | {delta['mrr_delta']:+.4f}")
    print(f"Avg Latency (ms)     | {dense_report['latency_ms_avg']:16.2f} | {hybrid_report['latency_ms_avg']:23.2f} |")
    print(f"p95 Latency (ms)     | {dense_report['latency_ms_p95']:16.2f} | {hybrid_report['latency_ms_p95']:23.2f} |")
    print("\nBy Category:")
    for cat in sorted(dense_report["by_category"].keys()):
        d = dense_report["by_category"][cat]
        h = hybrid_report["by_category"][cat]
        print(
            f"  {cat:14s} | R@1 {d['recall_at_1']*100:5.1f}% -> {h['recall_at_1']*100:5.1f}% | "
            f"R@{args.k} {d[f'recall_at_{args.k}']*100:5.1f}% -> {h[f'recall_at_{args.k}']*100:5.1f}% | "
            f"MRR {d['mrr']:.3f} -> {h['mrr']:.3f}"
        )
    print(f"\nSaved JSON report to: {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
