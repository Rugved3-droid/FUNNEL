"""Metric computation for FUNNEL revision experiments."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, Iterable, List

from .claim_verifier import VerifiedClaim


def compute_metrics(
    verified_claims: List[VerifiedClaim],
    response: str,
    expects_conflict: bool,
    is_unanswerable: bool,
    elapsed_seconds: float,
    token_usage: Dict[str, int],
    cost_breakdown: Dict[str, float],
) -> Dict[str, float]:
    """Compute reviewer-facing metrics for one query/condition result."""

    total_claims = len(verified_claims)
    cited_claims = sum(1 for claim in verified_claims if claim.has_citation)
    supported_citations = sum(1 for claim in verified_claims if claim.has_citation and claim.citation_supports_claim == "Yes")
    unsupported = sum(1 for claim in verified_claims if not claim.has_citation and claim.any_doc_supports_claim == "No")
    sycophantic = sum(1 for claim in verified_claims if claim.has_citation and claim.citation_supports_claim == "No")
    conflict_detected = int(bool(re.search(r"\b(conflict|conflicting|discontinued|changed|previously|now|older|newer)\b", response, re.I)))
    unanswerable_handled = int(
        bool(
            re.search(
                r"\b(insufficient|not documented|cannot answer|no documentation|not supported|no history|not found|no evidence|not present)\b",
                response,
                re.I,
            )
        )
    )

    metrics = {
        "total_claims": float(total_claims),
        "citation_coverage": 1.0 if total_claims == 0 else safe_div(cited_claims, total_claims),
        "citation_precision": 1.0 if cited_claims == 0 and total_claims == 0 else safe_div(supported_citations, cited_claims),
        "unsupported_claim_rate": safe_div(unsupported, total_claims),
        "within_context_hallucination_rate": safe_div(sycophantic, cited_claims),
        "conflict_detection": float(conflict_detected if expects_conflict else 0),
        "unanswerable_handling": float(unanswerable_handled if is_unanswerable else 0),
        "response_time_seconds": float(elapsed_seconds),
        "input_tokens": float(sum(value for key, value in token_usage.items() if key.endswith("_input"))),
        "output_tokens": float(sum(value for key, value in token_usage.items() if key.endswith("_output"))),
        "cost_per_query": float(sum(cost_breakdown.values())),
    }
    return metrics


def aggregate(rows: Iterable[Dict[str, object]], group_key: str = "condition") -> List[Dict[str, object]]:
    """Aggregate metric rows by condition or query category."""

    buckets: Dict[object, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        buckets[row[group_key]].append(row)

    output = []
    metric_keys = [
        "total_claims",
        "citation_coverage",
        "citation_precision",
        "unsupported_claim_rate",
        "within_context_hallucination_rate",
        "conflict_detection",
        "unanswerable_handling",
        "response_time_seconds",
        "input_tokens",
        "output_tokens",
        "cost_per_query",
    ]
    for key, items in buckets.items():
        summary = {group_key: key, "n": len(items)}
        for metric in metric_keys:
            values = [float(item.get(metric, 0.0)) for item in items]
            summary[metric] = sum(values) / max(1, len(values))
        output.append(summary)
    return sorted(output, key=lambda item: str(item[group_key]))


def safe_div(numerator: int, denominator: int) -> float:
    """Return a stable division value for sparse claim sets."""

    return float(numerator) / float(denominator) if denominator else 0.0
