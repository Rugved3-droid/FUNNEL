"""Stage 3 evidence-grounded synthesis for FUNNEL."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence

from config import SYNTHESIS_MODEL, UNANSWERABLE_THRESHOLD
from evaluation.llm import GeminiClient, estimate_cost, estimate_tokens
from prompts import SYNTHESIS_PROMPT
from stage2_reranking import format_documents


@dataclass
class SynthesisResult:
    """Response and accounting details from Stage 3 synthesis."""

    response: str
    elapsed_seconds: float
    token_usage: Dict[str, int]
    cost_breakdown: Dict[str, float]


def synthesize(query: str, documents: Sequence[Dict[str, object]], client: GeminiClient = None) -> SynthesisResult:
    """Generate a constrained cited answer or return an unanswerable response."""

    started = time.perf_counter()
    client = client or GeminiClient()
    if _below_unanswerable_threshold(documents):
        response = "Insufficient documentation to answer this query."
        input_tokens = estimate_tokens(query)
        output_tokens = estimate_tokens(response)
        return SynthesisResult(
            response=response,
            elapsed_seconds=time.perf_counter() - started,
            token_usage={"synthesis_input": input_tokens, "synthesis_output": output_tokens},
            cost_breakdown={"synthesis": estimate_cost(SYNTHESIS_MODEL, input_tokens, output_tokens)},
        )

    prompt = SYNTHESIS_PROMPT.format(query=query, documents=format_documents(documents))
    result = client.generate(prompt, model=SYNTHESIS_MODEL, temperature=0.0)
    response = validate_citation_coverage(result.text or fallback_cited_response(query, documents))
    return SynthesisResult(
        response=response,
        elapsed_seconds=time.perf_counter() - started,
        token_usage={"synthesis_input": result.input_tokens, "synthesis_output": result.output_tokens},
        cost_breakdown={"synthesis": estimate_cost(SYNTHESIS_MODEL, result.input_tokens, result.output_tokens)},
    )


def validate_citation_coverage(response: str) -> str:
    """Flag factual sentences that do not include bracketed document citations."""

    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", response) if sentence.strip()]
    uncited = [sentence for sentence in sentences if _looks_factual(sentence) and not re.search(r"\[Doc\s+\d+\]", sentence)]
    if not uncited:
        return response
    return response + f"\n\n[CITATION_VALIDATION_WARNING: {len(uncited)} potentially factual sentence(s) lack citations.]"


def fallback_cited_response(query: str, documents: Sequence[Dict[str, object]]) -> str:
    """Return a deterministic cited response for offline smoke tests."""

    if not documents:
        return "Insufficient documentation to answer this query."
    return f"The retrieved clinical documents contain relevant evidence for this query [Doc 1]. Query: {query}"


def _below_unanswerable_threshold(documents: Sequence[Dict[str, object]]) -> bool:
    return bool(documents) and float(documents[0].get("score", 0.0)) < UNANSWERABLE_THRESHOLD


def _looks_factual(sentence: str) -> bool:
    return bool(re.search(r"\b\d|\b(is|are|was|were|has|have|include|includes|diagnosis|medication|eGFR|HbA1c)\b", sentence, re.I))

