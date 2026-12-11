"""
RAG retrieval shared by the chat page and the evaluator:
query analysis -> exact ADA lookup + hybrid search -> re-ranking.
"""
import logging
from typing import Any, Dict, List

from app.data_ingestion.embeddings import VectorStore
from app.rag.query_analyzer import analyze_query

logger = logging.getLogger(__name__)


def retrieve_contracts(question: str, vs: VectorStore, top_k: int = 15) -> List[Dict[str, Any]]:
    """Return the contracts to put in the LLM context, most relevant first.

    Contracts named by their ADA come first: the ADA is not part of the embedded
    text, so semantic search alone cannot find a contract by its ID."""
    analysis = analyze_query(question)
    filters = analysis["filters"]
    logger.info(f"Query: '{question}' → filters={filters}, adas={analysis['adas']}")

    named = vs.get_contracts(analysis["adas"])
    try:
        found = vs.hybrid_search(analysis["semantic_query"], where_filters=filters or None, n_results=50)
    except Exception as e:
        logger.error(f"Hybrid search failed: {e}")
        found = vs.search_contracts(question, n_results=20)

    named_ids = {c["id"] for c in named}
    ranked = vs.rerank_results([c for c in found if c["id"] not in named_ids], question, top_k=top_k)
    return (named + ranked)[:top_k]
