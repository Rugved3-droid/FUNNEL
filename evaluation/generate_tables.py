"""Generate publication-oriented tables and examples from evaluation outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List

from .metrics import aggregate


DISPLAY_METRICS = [
    "citation_coverage",
    "citation_precision",
    "unsupported_claim_rate",
    "within_context_hallucination_rate",
    "conflict_detection",
    "unanswerable_handling",
    "response_time_seconds",
    "cost_per_query",
]


def generate_tables(results_path: str, output_dir: str) -> None:
    """Create Markdown tables and example-output files for the manuscript."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(Path(results_path))
    (out / "comparative_performance.md").write_text(markdown_comparative_table(rows), encoding="utf-8")
    (out / "performance_by_category.md").write_text(markdown_category_table(rows), encoding="utf-8")
    (out / "example_outputs.md").write_text(example_outputs(rows), encoding="utf-8")
    (out / "edge_case_report.md").write_text(edge_case_report(rows), encoding="utf-8")
    (out / "cost_breakdown.md").write_text(cost_breakdown_table(rows), encoding="utf-8")


def load_rows(path: Path) -> List[Dict[str, object]]:
    """Load JSON, JSONL, or CSV metric rows."""

    if path.suffix == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def markdown_comparative_table(rows: List[Dict[str, object]]) -> str:
    """Render condition-level comparative performance table."""

    summaries = aggregate(rows, "condition")
    by_condition = {str(row["condition"]): row for row in summaries}
    conditions = sorted(by_condition)
    lines = ["| Metric | " + " | ".join(conditions) + " |", "|" + "---|" * (len(conditions) + 1)]
    for metric in DISPLAY_METRICS:
        values = [format_float(float(by_condition[condition].get(metric, 0.0))) for condition in conditions]
        lines.append(f"| {metric} | " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def markdown_category_table(rows: List[Dict[str, object]]) -> str:
    """Render metric breakdown by query category and condition."""

    lines = ["| Category | Condition | Citation coverage | Citation precision | Unsupported claim rate | Cost/query |", "|---|---|---:|---:|---:|---:|"]
    for category in sorted({str(row["category"]) for row in rows}):
        category_rows = [row for row in rows if str(row["category"]) == category]
        for summary in aggregate(category_rows, "condition"):
            lines.append(
                "| {category} | {condition} | {coverage} | {precision} | {unsupported} | {cost} |".format(
                    category=category,
                    condition=summary["condition"],
                    coverage=format_float(float(summary["citation_coverage"])),
                    precision=format_float(float(summary["citation_precision"])),
                    unsupported=format_float(float(summary["unsupported_claim_rate"])),
                    cost=format_currency(float(summary["cost_per_query"])),
                )
            )
    return "\n".join(lines) + "\n"


def example_outputs(rows: List[Dict[str, object]], n: int = 3) -> str:
    """Format representative FUNNEL outputs with retrieved document metadata."""

    candidates = [row for row in rows if row.get("condition") == "C_funnel"]
    selected = candidates[:n]
    blocks = ["# Example Outputs"]
    for row in selected:
        blocks.append(f"## {row['query_id']}: {row['text']}")
        blocks.append(f"Category: {row['category']}")
        blocks.append(f"Corpus size: {row.get('corpus_doc_count')} documents; retrieved: {row.get('retrieved_doc_count')}")
        blocks.append("Response:")
        blocks.append(str(row.get("response", "")))
        blocks.append("")
    return "\n\n".join(blocks)


def edge_case_report(rows: List[Dict[str, object]]) -> str:
    """Summarize unanswerable/adversarial behavior by condition."""

    edge_rows = [row for row in rows if row.get("is_unanswerable") or row.get("is_adversarial")]
    lines = ["| Query | Condition | Unanswerable handled | Unsupported claim rate | Response excerpt |", "|---|---|---:|---:|---|"]
    for row in edge_rows:
        excerpt = str(row.get("response", "")).replace("\n", " ")[:180]
        lines.append(
            f"| {row.get('query_id')} | {row.get('condition')} | {format_float(float(row.get('unanswerable_handling', 0)))} | "
            f"{format_float(float(row.get('unsupported_claim_rate', 0)))} | {excerpt} |"
        )
    return "\n".join(lines) + "\n"


def cost_breakdown_table(rows: List[Dict[str, object]]) -> str:
    """Render per-stage average cost by condition."""

    conditions = sorted({str(row["condition"]) for row in rows})
    lines = ["| Condition | Embedding | Reranking | Synthesis | Total/query |", "|---|---:|---:|---:|---:|"]
    for condition in conditions:
        subset = [row for row in rows if row["condition"] == condition]
        totals = {"embedding": 0.0, "reranking": 0.0, "synthesis": 0.0}
        for row in subset:
            breakdown = row.get("cost_breakdown", {})
            if isinstance(breakdown, str):
                breakdown = json.loads(breakdown)
            for key in totals:
                totals[key] += float(breakdown.get(key, 0.0))
        n = max(1, len(subset))
        lines.append(
            f"| {condition} | {format_currency(totals['embedding'] / n)} | {format_currency(totals['reranking'] / n)} | "
            f"{format_currency(totals['synthesis'] / n)} | {format_currency(sum(totals.values()) / n)} |"
        )
    return "\n".join(lines) + "\n"


def format_float(value: float) -> str:
    """Format table numbers compactly."""

    return f"{value:.3f}"


def format_currency(value: float) -> str:
    """Format estimated dollar costs for manuscript tables."""

    return f"${value:.4f}"


def main() -> None:
    """CLI entry point for table generation."""

    parser = argparse.ArgumentParser(description="Generate publication tables from FUNNEL evaluation results.")
    parser.add_argument("--results", default="evaluation/results/metrics.json", help="metrics.json, raw_outputs.jsonl, or metrics.csv")
    parser.add_argument("--output-dir", default="evaluation/results/tables", help="Directory for generated Markdown tables.")
    args = parser.parse_args()
    generate_tables(args.results, args.output_dir)


if __name__ == "__main__":
    main()
