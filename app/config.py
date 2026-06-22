"""
Central configuration for the CosmosIQ backend.
Loads all secrets/settings from environment variables (via a .env file locally).
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # HF Spaces inference endpoint (your fine-tuned model)
    INFERENCE_URL: str = os.environ.get("INFERENCE_URL", "")

    # Qdrant Cloud
    QDRANT_URL: str = os.environ.get("QDRANT_URL", "")
    QDRANT_API_KEY: str = os.environ.get("QDRANT_API_KEY", "")
    QDRANT_COLLECTION: str = os.environ.get("QDRANT_COLLECTION", "cosmosiq_docs")

    # NASA Open APIs
    NASA_API_KEY: str = os.environ.get("NASA_API_KEY", "DEMO_KEY")

    # Path to the BM25 index pickle file (downloaded from your Kaggle output)
    BM25_INDEX_PATH: str = os.environ.get("BM25_INDEX_PATH", "./data/bm25_index.pkl")

    # Embedding model -- must match what was used to build the Qdrant index
    EMBED_MODEL_NAME: str = os.environ.get("EMBED_MODEL_NAME", "BAAI/bge-large-en-v1.5")


settings = Settings()


def validate_settings() -> list[str]:
    """Returns a list of missing/empty required settings, for a clear startup check."""
    missing = []
    if not settings.INFERENCE_URL:
        missing.append("INFERENCE_URL")
    if not settings.QDRANT_URL:
        missing.append("QDRANT_URL")
    if not settings.QDRANT_API_KEY:
        missing.append("QDRANT_API_KEY")
    return missing
