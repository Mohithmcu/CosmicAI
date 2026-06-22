"""
Hybrid retrieval: dense (Qdrant/BGE embeddings) + sparse (BM25), combined via
simple rank fusion. This mirrors the same logic verified in the training
notebook's retrieval evaluation step (89.8% hit_rate@5 on held-out test data).
"""
import pickle
import logging
from pathlib import Path

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger("cosmosiq-retrieval")

_qdrant_client = None
_embedder = None
_bm25 = None
_bm25_chunks = None


def load_retrieval_components():
    """
    Loads the embedder, Qdrant client, and BM25 index once at backend startup.
    Call this from the FastAPI startup event, not per-request.
    """
    global _qdrant_client, _embedder, _bm25, _bm25_chunks

    logger.info("Connecting to Qdrant...")
    _qdrant_client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)

    logger.info("Loading embedding model: " + settings.EMBED_MODEL_NAME)
    _embedder = SentenceTransformer(settings.EMBED_MODEL_NAME)

    bm25_path = Path(settings.BM25_INDEX_PATH)
    if not bm25_path.exists():
        raise FileNotFoundError(
            "BM25 index not found at " + str(bm25_path) + ". Download bm25_index.pkl "
            "from your Kaggle training output and place it at this path, or set "
            "BM25_INDEX_PATH in your .env to the correct location."
        )

    logger.info("Loading BM25 index from " + str(bm25_path))
    with open(bm25_path, "rb") as f:
        bm25_data = pickle.load(f)
        _bm25 = bm25_data["bm25"]
        _bm25_chunks = bm25_data["chunks"]

    logger.info("Retrieval components loaded successfully.")


def is_ready():
    return _qdrant_client is not None and _embedder is not None and _bm25 is not None


def dense_retrieve(query, k=5):
    """Returns the top-k chunks by dense (semantic) similarity, with payload data."""
    q_vec = _embedder.encode([query])[0].tolist()
    results = _qdrant_client.search(
        collection_name=settings.QDRANT_COLLECTION, query_vector=q_vec, limit=k
    )
    out = []
    for r in results:
        out.append({
            "doc_id": r.payload["doc_id"],
            "title": r.payload["title"],
            "text": r.payload["text"],
            "source": r.payload["source"],
            "url": r.payload["url"],
            "score": r.score,
        })
    return out


def sparse_retrieve(query, k=5):
    """Returns the top-k chunks by BM25 keyword score."""
    tokenized_query = query.lower().split()
    scores = _bm25.get_scores(tokenized_query)
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    out = []
    for i in top_idx:
        out.append({
            "doc_id": _bm25_chunks[i]["doc_id"],
            "title": _bm25_chunks[i]["title"],
            "text": _bm25_chunks[i]["text"],
            "source": _bm25_chunks[i]["source"],
            "url": _bm25_chunks[i]["url"],
            "score": float(scores[i]),
        })
    return out


def hybrid_retrieve(query, k=5):
    """
    Combines dense + sparse results via simple rank fusion (union, deduplicated
    by doc_id, ordered by first appearance). Same logic verified in the
    training notebook's evaluation.
    """
    dense_results = dense_retrieve(query, k=k * 2)
    sparse_results = sparse_retrieve(query, k=k * 2)

    combined = []
    seen_doc_ids = set()
    for r in dense_results + sparse_results:
        if r["doc_id"] not in seen_doc_ids:
            combined.append(r)
            seen_doc_ids.add(r["doc_id"])

    return combined[:k]
