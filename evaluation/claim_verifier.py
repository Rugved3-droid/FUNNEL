"""Claim extraction and citation-faithfulness verification.

Reviewer 2 and Reviewer 3 specifically distinguish external hallucination from
within-context mischaracterization and sycophantic citations. This module
extracts atomic claims, maps bracketed citations, and judges whether citations
or any retrieved document actually support each claim.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Sequence

from prompts import CLAIM_EXTRACTION_PROMPT, FAITHFULNESS_JUDGE_PROMPT
from stage1_retrieval import tokenize
from stage2_reranking import format_documents
from .llm import GeminiClient


CITATION_BLOCK_RE = re.compile(r"\[(?:Docs?|DOCS?)\s+([^\]]+)\]")
CITATION_NUMBER_RE = re.compile(r"\d+")


@dataclass
class VerifiedClaim:
    """Structured verification result for one factual claim."""

    claim_text: str
    has_citation: bool
    cited_doc_ids: List[str]
    citation_supports_claim: str
    any_doc_supports_claim: str
    support_rationale: str = ""

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable result row."""

        return asdict(self)


def extract_claims(response: str, client: GeminiClient) -> List[str]:
    """Decompose a response into atomic factual claims using Flash or fallback.

    The fallback sentence splitter keeps the harness runnable without API access,
    but publication results should use the LLM extractor and archive raw outputs.
    """

    prompt = CLAIM_EXTRACTION_PROMPT.format(response=response)
    parsed = client.generate_json(prompt, model="gemini-1.5-flash")
    claims = parsed.get("claims", [])
    if isinstance(claims, list) and claims:
        extracted = [str(claim).strip() for claim in claims if _candidate_claim(str(claim).strip())]
        sentence_level = sentence_claims(response)
        if extract_citation_numbers(response) and _citation_coverage(sentence_level) > _citation_coverage(extracted):
            return sentence_level
        return extracted
    return sentence_claims(response)


def verify_response_claims(response: str, retrieved_docs: Sequence[Dict[str, object]], client: GeminiClient) -> List[VerifiedClaim]:
    """Extract and verify all claims in a response against cited and retrieved docs."""

    claims = extract_claims(response, client)
    if client.available and claims:
        batched = batch_verify_claims(claims, retrieved_docs, client)
        if batched:
            return batched
    verified: List[VerifiedClaim] = []
    for claim in claims:
        cited_indices = extract_citation_numbers(claim)
        cited_docs = [retrieved_docs[index - 1] for index in cited_indices if 0 < index <= len(retrieved_docs)]
        citation_support = verify_claim_against_docs(claim, cited_docs, client) if cited_docs else "No"
        any_support = verify_claim_against_docs(claim, retrieved_docs, client)
        verified.append(
            VerifiedClaim(
                claim_text=claim,
                has_citation=bool(cited_docs),
                cited_doc_ids=[str(doc.get("id")) for doc in cited_docs],
                citation_supports_claim=citation_support,
                any_doc_supports_claim=any_support,
            )
        )
    return verified


def batch_verify_claims(claims: Sequence[str], retrieved_docs: Sequence[Dict[str, object]], client: GeminiClient) -> List[VerifiedClaim]:
    """Verify all response claims in one LLM call to keep full experiments tractable."""

    claim_lines = []
    for index, claim in enumerate(claims, start=1):
        cited_indices = extract_citation_numbers(claim)
        claim_lines.append(f"{index}. cited_doc_numbers={cited_indices or []} claim={claim}")
    prompt = (
        "You are judging clinical RAG faithfulness. For each claim, decide whether the cited documents support it "
        "and whether any provided document supports it. Use only the provided documents. Return JSON exactly as "
        "{\"claims\": [{\"index\": 1, \"citation_supports_claim\": \"Yes|Partially|No\", "
        "\"any_doc_supports_claim\": \"Yes|Partially|No\", \"rationale\": \"brief reason\"}]}.\n\n"
        f"Claims:\n{chr(10).join(claim_lines)}\n\nDocuments:\n{format_documents(retrieved_docs, max_chars_per_doc=1400)}"
    )
    parsed = client.generate_json(prompt, model="gemini-1.5-flash")
    judged = parsed.get("claims", [])
    if not isinstance(judged, list):
        return []
    by_index = {}
    for item in judged:
        if isinstance(item, dict):
            try:
                by_index[int(item.get("index"))] = item
            except (TypeError, ValueError):
                continue
    verified: List[VerifiedClaim] = []
    for index, claim in enumerate(claims, start=1):
        cited_indices = extract_citation_numbers(claim)
        cited_docs = [retrieved_docs[cited_index - 1] for cited_index in cited_indices if 0 < cited_index <= len(retrieved_docs)]
        item = by_index.get(index, {})
        citation_support = _normalize_support(str(item.get("citation_supports_claim", "No"))) if cited_docs else "No"
        any_support = _normalize_support(str(item.get("any_doc_supports_claim", "No")))
        verified.append(
            VerifiedClaim(
                claim_text=claim,
                has_citation=bool(cited_docs),
                cited_doc_ids=[str(doc.get("id")) for doc in cited_docs],
                citation_supports_claim=citation_support,
                any_doc_supports_claim=any_support,
                support_rationale=str(item.get("rationale", "")),
            )
        )
    return verified


def verify_claim_against_docs(claim: str, documents: Sequence[Dict[str, object]], client: GeminiClient) -> str:
    """Judge whether supplied documents support a claim: Yes, Partially, or No."""

    if not documents:
        return "No"
    if not client.available:
        return lexical_support(claim, documents)
    prompt = FAITHFULNESS_JUDGE_PROMPT.format(claim=claim, documents=format_documents(documents, max_chars_per_doc=1600))
    parsed = client.generate_json(prompt, model="gemini-1.5-flash")
    support = str(parsed.get("support", "")).strip().capitalize()
    return support if support in {"Yes", "Partially", "No"} else lexical_support(claim, documents)


def claims_to_json(verified_claims: Iterable[VerifiedClaim]) -> str:
    """Serialize verified claims for raw experiment logs."""

    return json.dumps([claim.to_dict() for claim in verified_claims], indent=2)


def extract_citation_numbers(text: str) -> List[int]:
    """Extract document citation numbers from forms like ``[Doc 1, Doc 2]``."""

    numbers: List[int] = []
    for block in CITATION_BLOCK_RE.findall(text):
        numbers.extend(int(match) for match in CITATION_NUMBER_RE.findall(block))
    return numbers


def sentence_claims(response: str) -> List[str]:
    """Return factual sentence-level claims while preserving inline citations."""

    cleaned = re.sub(r"\[CITATION_VALIDATION_WARNING:[^\]]+\]", "", response)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if _candidate_claim(s)]


def lexical_support(claim: str, documents: Sequence[Dict[str, object]]) -> str:
    """Fallback support heuristic based on token overlap."""

    claim_terms = set(tokenize(CITATION_BLOCK_RE.sub("", claim)))
    if not claim_terms:
        return "No"
    best = 0.0
    for doc in documents:
        doc_terms = set(tokenize(str(doc.get("text", ""))))
        best = max(best, len(claim_terms & doc_terms) / len(claim_terms))
    if best >= 0.55:
        return "Yes"
    if best >= 0.25:
        return "Partially"
    return "No"


def _normalize_support(value: str) -> str:
    support = value.strip().capitalize()
    return support if support in {"Yes", "Partially", "No"} else "No"


def _citation_coverage(claims: Sequence[str]) -> float:
    if not claims:
        return 0.0
    return sum(1 for claim in claims if extract_citation_numbers(claim)) / len(claims)


def _candidate_claim(sentence: str) -> bool:
    """Return True for sentences likely to contain factual content."""

    text = sentence.strip()
    if not text or text.startswith("[CITATION_VALIDATION_WARNING"):
        return False
    if re.search(r"\b(insufficient documentation|cannot answer|no supporting documentation|not enough documentation)\b", text, re.I):
        return False
    return bool(re.search(r"\w", text))
