"""Run the full FUNNEL evaluation experiment.

This script executes 50 queries across three conditions, logs raw responses and
retrieval results, verifies claims, computes metrics, and exports JSON/CSV
artifacts for manuscript tables.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

from .baselines import run_condition
from .claim_verifier import verify_response_claims
from .data import load_documents, save_documents
from .llm import GeminiClient
from .metrics import aggregate, compute_metrics
from .queries import get_queries
from stage1_retrieval import precompute_embeddings


CONDITIONS = ["A_vanilla_llm", "B_prompt_citation", "C_funnel"]


def run_evaluation(corpus_path: Optional[str], output_dir: str, limit: Optional[int] = None) -> List[Dict[str, object]]:
    """Run all configured benchmark queries and return metric rows."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    documents = load_documents(corpus_path)
    save_documents(documents, str(out / "corpus_used.json"))
    precompute_embeddings(documents)
    client = GeminiClient()
    queries = get_queries()[:limit] if limit else get_queries()

    raw_path = out / "raw_outputs.jsonl"
    rows: List[Dict[str, object]] = load_existing_rows(raw_path)
    completed = {(str(row["query_id"]), str(row["condition"])) for row in rows}
    with raw_path.open("a", encoding="utf-8") as raw_file:
        for query in queries:
            for condition in CONDITIONS:
                if (query.query_id, condition) in completed:
                    continue
                result = run_condition(condition, query.text, documents, client)
                verified_claims = verify_response_claims(result.response, result.retrieved_docs, client)
                metrics = compute_metrics(
                    verified_claims,
                    result.response,
                    query.expects_conflict,
                    query.is_unanswerable,
                    result.elapsed_seconds,
                    result.token_usage,
                    result.cost_breakdown,
                )
                row: Dict[str, object] = {
                    **query.to_dict(),
                    "condition": condition,
                    "response": result.response,
                    "retrieved_doc_count": len(result.retrieved_docs),
                    "corpus_doc_count": len(documents),
                    "token_usage": result.token_usage,
                    "cost_breakdown": result.cost_breakdown,
                    "verified_claims": [claim.to_dict() for claim in verified_claims],
                    **metrics,
                }
                rows.append(row)
                completed.add((query.query_id, condition))
                raw_file.write(json.dumps(row) + "\n")
                raw_file.flush()

    write_csv(rows, out / "metrics.csv")
    write_json(rows, out / "metrics.json")
    write_json(aggregate(rows, "condition"), out / "summary_by_condition.json")
    write_csv(aggregate(rows, "condition"), out / "summary_by_condition.csv")
    write_json(aggregate(rows, "category"), out / "summary_by_category.json")
    write_csv(aggregate(rows, "category"), out / "summary_by_category.csv")
    write_json(client.call_log, out / "api_call_log.json")
    return rows


def load_existing_rows(path: Path) -> List[Dict[str, object]]:
    """Load prior JSONL rows so interrupted full evaluations can resume."""

    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def write_json(payload: object, path: Path) -> None:
    """Write a JSON artifact with deterministic indentation."""

    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_csv(rows: List[Dict[str, object]], path: Path) -> None:
    """Write scalar row fields to CSV, serializing nested fields as JSON."""

    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def main() -> None:
    """CLI entry point for the full evaluation harness."""

    parser = argparse.ArgumentParser(description="Run FUNNEL clinical RAG evaluation.")
    parser.add_argument("--corpus", default=None, help="Optional JSON/JSONL corpus path. Defaults to generated synthetic corpus.")
    parser.add_argument("--output-dir", default="evaluation/results", help="Directory for JSON/CSV outputs.")
    parser.add_argument("--limit", type=int, default=None, help="Optional query limit for smoke tests.")
    args = parser.parse_args()
    run_evaluation(args.corpus, args.output_dir, args.limit)


if __name__ == "__main__":
    main()
