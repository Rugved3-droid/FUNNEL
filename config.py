"""Configuration constants for the FUNNEL clinical RAG pipeline."""

RETRIEVAL_WEIGHTS = {
    "semantic": 0.45,
    "keyword": 0.35,
    "temporal": 0.20,
}

TEMPORAL_DECAY_DAYS = 730
STAGE1_TOP_K = 50
STAGE2_TOP_K = 10
UNANSWERABLE_THRESHOLD = 0.03
BM25_K1 = 1.5
BM25_B = 0.75
EMBEDDING_MODEL = "embedding-001"
RERANKING_MODEL = "gemini-1.5-flash"
SYNTHESIS_MODEL = "gemini-1.5-pro"
EMBEDDING_BATCH_SIZE = 20
EMBEDDINGS_CACHE_PATH = "embeddings_cache.json"

