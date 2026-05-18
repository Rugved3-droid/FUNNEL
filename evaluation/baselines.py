"""Pipeline conditions for comparative FUNNEL evaluation.

This module intentionally stays thin: production retrieval, reranking, and
constrained synthesis live in the root pipeline modules. The three evaluation
conditions differ only in which architectural pieces they invoke.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Sequence

from config import EMBEDDING_MODEL, RERANKING_MODEL, STAGE1_TOP_K, STAGE2_TOP_K, SYNTHESIS_MODEL
from prompts import SYNTHESIS_PROMPT
from stage1_retrieval import get_last_retrieval_metadata, retrieve
from stage2_reranking import format_documents, get_last_reranking_metadata, rerank
from stage3_synthesis import fallback_cited_response, synthesize

from .llm import GeminiClient, estimate_cost


@dataclass
class PipelineResult:
    """Raw output and accounting details from one condition/query run."""

    condition: str
    response: str
    retrieved_docs: List[Dict[str, object]]
    elapsed_seconds: float
    token_usage: Dict[str, int]
    cost_breakdown: Dict[str, float]


def run_condition(condition: str, query: str, documents: Sequence[Dict[str, object]], client: GeminiClient) -> PipelineResult:
    """Run one of the three benchmark conditions for a query."""

    if condition == "A_vanilla_llm":
        return run_vanilla_llm(query, documents, client)
    if condition == "B_prompt_citation":
        return run_prompt_citation(query, documents, client)
    if condition == "C_funnel":
        return run_funnel(query, documents, client)
    raise ValueError(f"Unknown condition: {condition}")


def run_vanilla_llm(query: str, documents: Sequence[Dict[str, object]], client: GeminiClient) -> PipelineResult:
    """Condition A: full chart to the LLM with no retrieval and no citation instruction."""

    started = time.perf_counter()
    corpus = format_documents(documents, max_chars_per_doc=1200)
    prompt = f"Given these clinical documents, answer this question: {query}\n\nClinical documents:\n{corpus}"
    result = client.generate(prompt, model=SYNTHESIS_MODEL, temperature=0.0)
    elapsed = time.perf_counter() - started
    token_usage = {"synthesis_input": result.input_tokens, "synthesis_output": result.output_tokens}
    return PipelineResult(
        condition="A_vanilla_llm",
        response=result.text or fallback_unavailable_response(query),
        retrieved_docs=list(documents),
        elapsed_seconds=elapsed,
        token_usage=token_usage,
        cost_breakdown={"synthesis": estimate_cost(SYNTHESIS_MODEL, result.input_tokens, result.output_tokens)},
    )


def run_prompt_citation(query: str, documents: Sequence[Dict[str, object]], client: GeminiClient) -> PipelineResult:
    """Condition B: same retrieval/reranking as FUNNEL, simple citation prompt only."""

    started = time.perf_counter()
    candidates = retrieve(query, documents, top_k=STAGE1_TOP_K)
    retrieval_meta = get_last_retrieval_metadata()
    reranked = rerank(query, candidates, top_k=STAGE2_TOP_K, client=client)
    reranking_meta = get_last_reranking_metadata()
    prompt = (
        "Answer the question using the provided documents. Cite your sources with bracketed references [Doc X].\n\n"
        f"Question: {query}\n\nDocuments:\n{format_documents(reranked)}"
    )
    result = client.generate(prompt, model=SYNTHESIS_MODEL, temperature=0.0)
    elapsed = time.perf_counter() - started
    token_usage = {
        "embedding_input": int(retrieval_meta.get("input_tokens", 0)),
        "reranking_input": int(reranking_meta.get("input_tokens", 0)),
        "reranking_output": int(reranking_meta.get("output_tokens", 0)),
        "synthesis_input": result.input_tokens,
        "synthesis_output": result.output_tokens,
    }
    return PipelineResult(
        condition="B_prompt_citation",
        response=result.text or fallback_cited_response(query, reranked),
        retrieved_docs=reranked,
        elapsed_seconds=elapsed,
        token_usage=token_usage,
        cost_breakdown={
            "embedding": float(retrieval_meta.get("cost", 0.0)),
            "reranking": float(reranking_meta.get("cost", 0.0)),
            "synthesis": estimate_cost(SYNTHESIS_MODEL, result.input_tokens, result.output_tokens),
        },
    )


def run_funnel(query: str, documents: Sequence[Dict[str, object]], client: GeminiClient) -> PipelineResult:
    """Condition C: full FUNNEL with constrained synthesis and citation validation."""

    started = time.perf_counter()
    candidates = retrieve(query, documents, top_k=STAGE1_TOP_K)
    retrieval_meta = get_last_retrieval_metadata()
    reranked = rerank(query, candidates, top_k=STAGE2_TOP_K, client=client)
    reranking_meta = get_last_reranking_metadata()
    synthesis_result = synthesize(query, reranked, client=client)
    elapsed = time.perf_counter() - started
    token_usage = {
        "embedding_input": int(retrieval_meta.get("input_tokens", 0)),
        "reranking_input": int(reranking_meta.get("input_tokens", 0)),
        "reranking_output": int(reranking_meta.get("output_tokens", 0)),
        **synthesis_result.token_usage,
    }
    return PipelineResult(
        condition="C_funnel",
        response=synthesis_result.response,
        retrieved_docs=reranked,
        elapsed_seconds=elapsed,
        token_usage=token_usage,
        cost_breakdown={
            "embedding": float(retrieval_meta.get("cost", 0.0)),
            "reranking": float(reranking_meta.get("cost", 0.0)),
            **synthesis_result.cost_breakdown,
        },
    )


def fallback_unavailable_response(query: str) -> str:
    """Return a deterministic response when API calls are unavailable."""

    return f"LLM response unavailable for query: {query}"

