"""Stage 2 LLM reranking for FUNNEL."""

from __future__ import annotations

import json
import time
from typing import Dict, Iterable, List, Sequence

from config import RERANKING_MODEL, STAGE2_TOP_K
from evaluation.llm import GeminiClient, estimate_cost, estimate_tokens
from prompts import RERANKING_PROMPT


LAST_RERANKING_METADATA: Dict[str, object] = {}


def rerank(query: str, candidates: Sequence[Dict[str, object]], top_k: int = STAGE2_TOP_K, client: GeminiClient = None) -> List[Dict[str, object]]:
    """Rank Stage 1 candidates by clinical relevance and return the top results."""

    started = time.perf_counter()
    client = client or GeminiClient()
    documents_text = format_documents(candidates, max_chars_per_doc=500)
    prompt = RERANKING_PROMPT.format(query=query, documents=documents_text)
    input_tokens = estimate_tokens(prompt)
    if client.available:
        result = client.generate(prompt, model=RERANKING_MODEL, temperature=0.0)
        output_tokens = result.output_tokens
        parsed = _parse_json_object(result.text)
        ranked_ids = [str(doc_id) for doc_id in parsed.get("doc_ids", [])]
    else:
        output_tokens = 0
        ranked_ids = []

    by_id = {str(doc.get("id")): dict(doc) for doc in candidates}
    reranked = [by_id[doc_id] for doc_id in ranked_ids if doc_id in by_id]
    seen = {str(doc.get("id")) for doc in reranked}
    for doc in candidates:
        if len(reranked) >= top_k:
            break
        doc_id = str(doc.get("id"))
        if doc_id not in seen:
            reranked.append(dict(doc))
            seen.add(doc_id)

    LAST_RERANKING_METADATA.clear()
    LAST_RERANKING_METADATA.update(
        {
            "model": RERANKING_MODEL,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "elapsed_seconds": time.perf_counter() - started,
            "cost": estimate_cost(RERANKING_MODEL, input_tokens, output_tokens),
        }
    )
    return reranked[:top_k]


def format_documents(documents: Iterable[Dict[str, object]], max_chars_per_doc: int = 1800) -> str:
    """Format documents with stable bracket labels for prompts and citations."""

    blocks = []
    for index, doc in enumerate(documents, start=1):
        text = str(doc.get("text", ""))[:max_chars_per_doc]
        blocks.append(f"[Doc {index}] id={doc.get('id')} date={doc.get('timestamp')} type={doc.get('type')}\n{text}")
    return "\n\n".join(blocks)


def get_last_reranking_metadata() -> Dict[str, object]:
    """Return metadata for the most recent reranking call."""

    return dict(LAST_RERANKING_METADATA)


def _parse_json_object(text: str) -> Dict[str, object]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}
