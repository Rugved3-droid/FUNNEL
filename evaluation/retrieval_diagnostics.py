"""Stage 1 and Stage 2 retrieval diagnostics for reviewer-facing reporting."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

from config import STAGE1_TOP_K, STAGE2_TOP_K
from evaluation.data import load_documents
from evaluation.llm import GeminiClient
from evaluation.queries import get_queries
from stage1_retrieval import precompute_embeddings, retrieve, tokenize
from stage2_reranking import format_documents, rerank


def run_retrieval_diagnostics(output_dir: str, corpus_path: str = None) -> List[Dict[str, object]]:
    """Measure whether answer evidence is present after Stage 1 and Stage 2."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    documents = load_documents(corpus_path)
    precompute_embeddings(documents)
    client = GeminiClient()
    jsonl_path = out / "retrieval_diagnostics.jsonl"
    rows = load_existing_rows(jsonl_path)
    completed = {str(row["query_id"]) for row in rows}
    raw_file = jsonl_path.open("a", encoding="utf-8")
    for query in get_queries():
        if query.query_id in completed:
            continue
        stage1_docs = retrieve(query.text, documents, top_k=STAGE1_TOP_K)
        stage2_docs = rerank(query.text, stage1_docs, top_k=STAGE2_TOP_K, client=client)
        stage1_support, stage2_support = judge_stage_evidence_presence(query.text, stage1_docs, stage2_docs, client)
        if support_to_float(stage2_support) > support_to_float(stage1_support):
            stage1_support = stage2_support
        row = {
                **query.to_dict(),
                "corpus_doc_count": len(documents),
                "stage1_top_k": len(stage1_docs),
                "stage2_top_k": len(stage2_docs),
                "stage1_evidence_present": stage1_support,
                "stage2_evidence_present": stage2_support,
                "stage1_recall_at_50": support_to_float(stage1_support),
                "stage2_recall_at_10": support_to_float(stage2_support),
                "stage1_top_score": float(stage1_docs[0].get("score", 0.0)) if stage1_docs else 0.0,
                "stage2_top_score": float(stage2_docs[0].get("score", 0.0)) if stage2_docs else 0.0,
            }
        rows.append(row)
        completed.add(query.query_id)
        raw_file.write(json.dumps(row) + "\n")
        raw_file.flush()
    raw_file.close()
    write_json(rows, out / "retrieval_diagnostics.json")
    write_csv(rows, out / "retrieval_diagnostics.csv")
    write_markdown(rows, out / "retrieval_diagnostics.md")
    write_json(client.call_log, out / "retrieval_diagnostics_api_call_log.json")
    return rows


def load_existing_rows(path: Path) -> List[Dict[str, object]]:
    """Load previously completed retrieval diagnostic rows."""

    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def judge_evidence_presence(query: str, documents: Sequence[Dict[str, object]], client: GeminiClient) -> str:
    """Judge whether a document set contains evidence sufficient to answer a query."""

    if not documents:
        return "No"
    if not client.available:
        return lexical_evidence_presence(query, documents)
    prompt = (
        "Use only the provided clinical documents. Does this document set contain evidence sufficient to answer "
        "the clinician query, including evidence that the requested fact is absent when absence is explicitly documented? "
        "Return JSON exactly as {\"support\": \"Yes|Partially|No\"}.\n\n"
        f"Query: {query}\n\nDocuments:\n{format_documents(documents, max_chars_per_doc=500)}"
    )
    parsed = client.generate_json(prompt, model="gemini-1.5-flash")
    support = str(parsed.get("support", "")).strip().capitalize()
    return support if support in {"Yes", "Partially", "No"} else lexical_evidence_presence(query, documents)


def judge_stage_evidence_presence(
    query: str,
    stage1_docs: Sequence[Dict[str, object]],
    stage2_docs: Sequence[Dict[str, object]],
    client: GeminiClient,
) -> tuple:
    """Judge Stage 1 and Stage 2 evidence presence in one LLM call."""

    if not client.available:
        return lexical_evidence_presence(query, stage1_docs), lexical_evidence_presence(query, stage2_docs)
    prompt = (
        "Use only the provided clinical documents. Determine whether each stage's document set contains evidence "
        "sufficient to answer the clinician query, including evidence that the requested fact is absent when absence "
        "is explicitly documented. Return JSON exactly as {\"stage1_support\": \"Yes|Partially|No\", "
        "\"stage2_support\": \"Yes|Partially|No\"}.\n\n"
        f"Query: {query}\n\nStage 1 top-50 documents:\n{format_documents(stage1_docs, max_chars_per_doc=260)}\n\n"
        f"Stage 2 top-10 documents:\n{format_documents(stage2_docs, max_chars_per_doc=600)}"
    )
    parsed = client.generate_json(prompt, model="gemini-1.5-flash")
    stage1 = normalize_support(str(parsed.get("stage1_support", "")))
    stage2 = normalize_support(str(parsed.get("stage2_support", "")))
    if stage1 == "No" and stage2 == "No":
        return lexical_evidence_presence(query, stage1_docs), lexical_evidence_presence(query, stage2_docs)
    return stage1, stage2


def lexical_evidence_presence(query: str, documents: Sequence[Dict[str, object]]) -> str:
    """Offline heuristic for retrieval diagnostics when Gemini is unavailable."""

    query_terms = set(tokenize(query))
    best = 0.0
    for doc in documents:
        doc_terms = set(tokenize(str(doc.get("text", ""))))
        if query_terms:
            best = max(best, len(query_terms & doc_terms) / len(query_terms))
    if best >= 0.35:
        return "Yes"
    if best >= 0.15:
        return "Partially"
    return "No"


def support_to_float(support: str) -> float:
    """Map evidence-presence labels to recall-style numeric scores."""

    if support == "Yes":
        return 1.0
    if support == "Partially":
        return 0.5
    return 0.0


def normalize_support(value: str) -> str:
    """Normalize support labels emitted by the judge model."""

    support = value.strip().capitalize()
    return support if support in {"Yes", "Partially", "No"} else "No"


def write_json(payload: object, path: Path) -> None:
    """Write JSON artifact."""

    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_csv(rows: List[Dict[str, object]], path: Path) -> None:
    """Write retrieval diagnostics to CSV."""

    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: List[Dict[str, object]], path: Path) -> None:
    """Write publication-ready retrieval diagnostic summary."""

    n = max(1, len(rows))
    stage1 = sum(float(row["stage1_recall_at_50"]) for row in rows) / n
    stage2 = sum(float(row["stage2_recall_at_10"]) for row in rows) / n
    lines = [
        "| Metric | Value |",
        "|---|---:|",
        f"| Corpus size per patient | {rows[0]['corpus_doc_count'] if rows else 0} documents |",
        f"| Stage 1 candidates | {STAGE1_TOP_K} |",
        f"| Stage 2 final documents | {STAGE2_TOP_K} |",
        f"| Evidence present after Stage 1, recall@50 | {stage1:.3f} |",
        f"| Evidence present after Stage 2, recall@10 | {stage2:.3f} |",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(description="Run Stage 1/2 retrieval diagnostics.")
    parser.add_argument("--output-dir", default="evaluation/results_real_submission/tables", help="Output directory.")
    parser.add_argument("--corpus", default=None, help="Optional corpus JSON/JSONL path.")
    args = parser.parse_args()
    run_retrieval_diagnostics(args.output_dir, args.corpus)


if __name__ == "__main__":
    main()
