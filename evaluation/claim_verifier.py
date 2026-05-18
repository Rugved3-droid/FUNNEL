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
from typing import Dict, Iterable, List, Optional, Sequence

from prompts import CLAIM_EXTRACTION_PROMPT, FAITHFULNESS_JUDGE_PROMPT
from stage1_retrieval import tokenize
from stage2_reranking import format_documents
from .llm import GeminiClient


CITATION_RE = re.compile(r"\[Doc\s+(\d+)\]")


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
        return [str(claim).strip() for claim in claims if str(claim).strip()]
    cleaned = re.sub(r"\[CITATION_VALIDATION_WARNING:[^\]]+\]", "", response)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if _candidate_claim(s)]


def verify_response_claims(response: str, retrieved_docs: Sequence[Dict[str, object]], client: GeminiClient) -> List[VerifiedClaim]:
    """Extract and verify all claims in a response against cited and retrieved docs."""

    claims = extract_claims(response, client)
    verified: List[VerifiedClaim] = []
    for claim in claims:
        cited_indices = [int(match) for match in CITATION_RE.findall(claim)]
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


def lexical_support(claim: str, documents: Sequence[Dict[str, object]]) -> str:
    """Fallback support heuristic based on token overlap."""

    claim_terms = set(tokenize(re.sub(r"\[Doc\s+\d+\]", "", claim)))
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


def _candidate_claim(sentence: str) -> bool:
    """Return True for sentences likely to contain factual content."""

    text = sentence.strip()
    if not text or text.startswith("[CITATION_VALIDATION_WARNING"):
        return False
    return bool(re.search(r"\w", text))
