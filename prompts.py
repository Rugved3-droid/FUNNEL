"""Prompt templates used by the FUNNEL pipeline and evaluation harness."""

RERANKING_PROMPT = """Rank the following clinical documents by relevance to the question.
Return only a JSON object like {{"doc_ids": ["doc1", "doc2"]}}.

Question: {query}

Documents:
{documents}"""

SYNTHESIS_PROMPT = """You are a clinical chart synthesis system. Answer only from the supplied documents.
Every factual claim must include one or more bracketed citations using the exact document labels,
for example [Doc 3]. Every sentence that states a chart fact must include a citation in that same
sentence. If evidence conflicts across time periods, explicitly describe the conflict
and cite both older and newer evidence with their dates. If the documents do not contain information
to answer the question, say 'Insufficient documentation to answer this query.'
Do not use external medical knowledge or treatment guidelines.
Use the smallest set of specific citations that directly supports each claim; do not cite every
provided document unless every provided document is directly relevant to that exact claim.

Question: {query}

Documents:
{documents}"""

CLAIM_EXTRACTION_PROMPT = """Decompose the response into atomic factual clinical claims.
Exclude headings, disclaimers, citation-warning metadata, and purely stylistic text.
Preserve any bracketed document citations from the original response in the claim text.
Return JSON: {{"claims": ["..."]}}.

Response:
{response}"""

FAITHFULNESS_JUDGE_PROMPT = """You are judging citation faithfulness. Determine whether the
provided clinical document text supports the claim. Answer exactly one of Yes, Partially,
or No in JSON as {{"support": "Yes|Partially|No", "rationale": "brief reason"}}.
Do not use outside knowledge.

Claim: {claim}

Documents:
{documents}"""
