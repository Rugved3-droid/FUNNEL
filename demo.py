"""Run one FUNNEL example query end to end."""

from __future__ import annotations

from evaluation.data import load_documents
from stage1_retrieval import precompute_embeddings, retrieve
from stage2_reranking import rerank
from stage3_synthesis import synthesize


def main() -> None:
    """Load the synthetic corpus, run all three stages, and print the answer."""

    documents = load_documents(None)
    query = "Is the patient still taking lisinopril or was it discontinued?"
    print(f"Loaded {len(documents)} clinical documents.")
    precompute_embeddings(documents)
    candidates = retrieve(query, documents)
    reranked = rerank(query, candidates)
    result = synthesize(query, reranked)
    print("\nQuery:")
    print(query)
    print("\nFUNNEL response:")
    print(result.response)


if __name__ == "__main__":
    main()
