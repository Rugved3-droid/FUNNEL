"""Stage 1 hybrid retrieval for FUNNEL.

Stage 1 combines real semantic embeddings from Google ``embedding-001``, BM25
keyword relevance, and exponential temporal recency. Document embeddings are
cached on disk and in memory so full evaluation runs do not repeatedly embed the
same synthetic corpus.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

try:
    import google.generativeai as genai
except ImportError:  # pragma: no cover
    genai = None

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

from config import (
    BM25_B,
    BM25_K1,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_FALLBACKS,
    EMBEDDINGS_CACHE_PATH,
    RETRIEVAL_WEIGHTS,
    STAGE1_TOP_K,
    TEMPORAL_DECAY_DAYS,
)
from evaluation.llm import estimate_cost, estimate_tokens


TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
STOP_WORDS = {"the", "and", "or", "a", "an", "of", "to", "is", "are", "was", "were", "has", "have", "this", "patient"}
DOCUMENT_EMBEDDINGS: Dict[str, List[float]] = {}
QUERY_EMBEDDINGS: Dict[str, List[float]] = {}
LAST_RETRIEVAL_METADATA: Dict[str, object] = {}
ACTIVE_EMBEDDING_MODEL = EMBEDDING_MODEL


def precompute_embeddings(
    documents: Sequence[Dict[str, object]],
    cache_path: str = EMBEDDINGS_CACHE_PATH,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> Dict[str, List[float]]:
    """Embed all corpus documents once and persist vectors by document id.

    When ``GOOGLE_API_KEY`` and ``google-generativeai`` are available, embeddings
    are produced with Google ``embedding-001``. Without API access, deterministic
    hash embeddings are used so offline smoke tests still execute end to end.
    """

    started = time.perf_counter()
    cache = _load_embedding_cache(cache_path)
    missing = [doc for doc in documents if _doc_cache_key(doc) not in cache]
    used_api = _embedding_api_available()
    embedded_count = 0

    for batch in _chunks(missing, batch_size):
        vectors = _embed_document_batch(batch) if used_api else [_fallback_embedding(str(doc.get("text", ""))) for doc in batch]
        for doc, vector in zip(batch, vectors):
            cache[_doc_cache_key(doc)] = vector
            embedded_count += 1

    _save_embedding_cache(cache, cache_path)
    DOCUMENT_EMBEDDINGS.clear()
    for doc in documents:
        key = _doc_cache_key(doc)
        DOCUMENT_EMBEDDINGS[str(doc.get("id"))] = list(cache[key])

    LAST_RETRIEVAL_METADATA["precompute"] = {
        "embedding_model": ACTIVE_EMBEDDING_MODEL,
        "used_api": used_api,
        "embedded_count": embedded_count,
        "cache_path": cache_path,
        "elapsed_seconds": time.perf_counter() - started,
        "input_tokens": sum(estimate_tokens(str(doc.get("text", ""))) for doc in missing),
        "cost": estimate_cost(EMBEDDING_MODEL, sum(estimate_tokens(str(doc.get("text", ""))) for doc in missing), 0),
    }
    return DOCUMENT_EMBEDDINGS


def retrieve(
    query: str,
    documents: Sequence[Dict[str, object]],
    top_k: int = STAGE1_TOP_K,
    cache_path: str = EMBEDDINGS_CACHE_PATH,
) -> List[Dict[str, object]]:
    """Return top Stage 1 candidates with semantic, BM25, and temporal scores."""

    started = time.perf_counter()
    if not _documents_have_embeddings(documents):
        precompute_embeddings(documents, cache_path=cache_path)

    query_embedding = embed_query(query)
    query_terms = tokenize(query)
    doc_terms = [tokenize(str(doc.get("text", ""))) for doc in documents]
    doc_freq = Counter(term for terms in doc_terms for term in set(terms))
    avg_len = sum(len(terms) for terms in doc_terms) / max(1, len(doc_terms))
    latest = max((_parse_date(str(doc.get("timestamp", ""))) for doc in documents), default=date.today())

    scored: List[Dict[str, object]] = []
    for doc, terms in zip(documents, doc_terms):
        text_counter = Counter(terms)
        bm25 = _bm25(query_terms, text_counter, len(terms), avg_len, doc_freq, len(documents))
        bm25_norm = bm25 / (bm25 + 5.0) if bm25 > 0 else 0.0
        age_days = max(0, (latest - _parse_date(str(doc.get("timestamp", "")))).days)
        temporal = math.exp(-math.log(2.0) * age_days / float(TEMPORAL_DECAY_DAYS))
        semantic = _cosine_01(query_embedding, DOCUMENT_EMBEDDINGS[str(doc.get("id"))])
        score = (
            RETRIEVAL_WEIGHTS["semantic"] * semantic
            + RETRIEVAL_WEIGHTS["keyword"] * bm25_norm
            + RETRIEVAL_WEIGHTS["temporal"] * temporal
        )
        enriched = dict(doc)
        enriched.update(
            {
                "score": score,
                "semantic_score": semantic,
                "bm25_score": bm25_norm,
                "temporal_score": temporal,
            }
        )
        scored.append(enriched)

    result = sorted(scored, key=lambda item: float(item["score"]), reverse=True)[:top_k]
    query_tokens = estimate_tokens(query)
    LAST_RETRIEVAL_METADATA["last_query"] = {
        "embedding_model": ACTIVE_EMBEDDING_MODEL,
        "query": query,
        "corpus_doc_count": len(documents),
        "returned_doc_count": len(result),
        "input_tokens": query_tokens,
        "elapsed_seconds": time.perf_counter() - started,
        "cost": estimate_cost(EMBEDDING_MODEL, query_tokens, 0),
    }
    return result


def embed_query(query: str) -> List[float]:
    """Embed a query once per process and reuse it across evaluation conditions."""

    if query in QUERY_EMBEDDINGS:
        return QUERY_EMBEDDINGS[query]
    if _embedding_api_available():
        vector = _embed_text(query, task_type="retrieval_query")
    else:
        vector = _fallback_embedding(query)
    QUERY_EMBEDDINGS[query] = vector
    return vector


def get_last_retrieval_metadata() -> Dict[str, object]:
    """Return timing, token, and cost metadata from the most recent retrieval."""

    return dict(LAST_RETRIEVAL_METADATA.get("last_query", {}))


def tokenize(text: str) -> List[str]:
    """Tokenize text for BM25 and fallback verification."""

    return [token.lower() for token in TOKEN_RE.findall(text) if token.lower() not in STOP_WORDS]


def _embed_document_batch(documents: Sequence[Dict[str, object]]) -> List[List[float]]:
    contents = [str(doc.get("text", "")) for doc in documents]
    try:
        response = _embed_content(content=contents, task_type="retrieval_document")
        embedding = response.get("embedding", [])
        if embedding and isinstance(embedding[0], list):
            return [list(map(float, vector)) for vector in embedding]
    except Exception:
        pass
    return [_embed_text(content, task_type="retrieval_document") for content in contents]


def _embed_text(text: str, task_type: str) -> List[float]:
    response = _embed_content(content=text, task_type=task_type)
    embedding = response.get("embedding", [])
    return list(map(float, embedding)) if embedding else _fallback_embedding(text)


def _embed_content(content: object, task_type: str) -> Dict[str, object]:
    """Call Gemini embeddings, trying the paper model before current aliases."""

    global ACTIVE_EMBEDDING_MODEL
    last_error = None
    for model in [EMBEDDING_MODEL] + EMBEDDING_MODEL_FALLBACKS:
        try:
            response = genai.embed_content(model=model, content=content, task_type=task_type)
            ACTIVE_EMBEDDING_MODEL = model
            return response
        except Exception as exc:
            last_error = exc
            continue
    raise last_error


def _embedding_api_available() -> bool:
    if not os.getenv("GOOGLE_API_KEY") or genai is None:
        return False
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    return True


def _documents_have_embeddings(documents: Sequence[Dict[str, object]]) -> bool:
    return all(str(doc.get("id")) in DOCUMENT_EMBEDDINGS for doc in documents)


def _load_embedding_cache(cache_path: str) -> Dict[str, List[float]]:
    path = Path(cache_path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {str(key): list(map(float, value)) for key, value in payload.items()}


def _save_embedding_cache(cache: Dict[str, List[float]], cache_path: str) -> None:
    path = Path(cache_path)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(cache, handle)


def _doc_cache_key(doc: Dict[str, object]) -> str:
    return str(doc.get("id"))


def _fallback_embedding(text: str, dimensions: int = 256) -> List[float]:
    vector = [0.0] * dimensions
    for token in tokenize(text):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _cosine_01(left: Sequence[float], right: Sequence[float]) -> float:
    if np is not None:
        left_arr = np.asarray(left, dtype=float)
        right_arr = np.asarray(right, dtype=float)
        denom = float(np.linalg.norm(left_arr) * np.linalg.norm(right_arr))
        cosine = float(np.dot(left_arr, right_arr) / denom) if denom else 0.0
    else:
        denom = math.sqrt(sum(x * x for x in left)) * math.sqrt(sum(y * y for y in right))
        cosine = sum(x * y for x, y in zip(left, right)) / denom if denom else 0.0
    return max(0.0, min(1.0, (cosine + 1.0) / 2.0))


def _bm25(query_terms: Sequence[str], doc_counter: Counter, doc_len: int, avg_len: float, doc_freq: Counter, n_docs: int) -> float:
    score = 0.0
    for term in query_terms:
        df = doc_freq.get(term, 0)
        if df == 0:
            continue
        idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        freq = doc_counter.get(term, 0)
        denom = freq + BM25_K1 * (1 - BM25_B + BM25_B * doc_len / max(1.0, avg_len))
        score += idf * (freq * (BM25_K1 + 1)) / max(denom, 1e-9)
    return score


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return date.today()


def _chunks(items: Sequence[Dict[str, object]], size: int) -> Iterable[Sequence[Dict[str, object]]]:
    for index in range(0, len(items), size):
        yield items[index : index + size]
