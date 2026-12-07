"""Environment-based settings. No secrets are hardcoded."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _path(env_name: str, default: str) -> Path:
    p = Path(os.getenv(env_name, default))
    return p if p.is_absolute() else ROOT / p


# LLM provider for the agent: "ollama" (default, local, no API key), "anthropic" or "gemini" (optional,
# each with its own key). An empty LLM_PROVIDER means the default.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").strip().lower() or "ollama"
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")   # Gemini API key (Google AI Studio)

# Ollama (local models). From Python on Windows use http://localhost:11434 (the container publishes that
# port); http://ollama:11434 only resolves inside the Docker network. Numeric values are kept as text here and
# validated with a clear message when the model is built.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip()
OLLAMA_NUM_CTX = os.getenv("OLLAMA_NUM_CTX", "8192").strip()        # context window in tokens (prompt + tools + results)
OLLAMA_TEMPERATURE = os.getenv("OLLAMA_TEMPERATURE", "0").strip()   # 0 = most deterministic tool calling
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m").strip()   # how long the server keeps the model in RAM after a request (the compose default is 5m)
OLLAMA_TIMEOUT = os.getenv("OLLAMA_TIMEOUT", "600").strip()         # seconds per request (CPU inference is slow; the first one loads the model)

# Used when LLM_MODEL is not set (anthropic/gemini). "gemini-flash-latest" is Google's alias for the newest Flash
# model; pin LLM_MODEL for reproducible runs. Ollama's model is OLLAMA_MODEL.
DEFAULT_LLM_MODELS = {"ollama": "qwen2.5:3b", "anthropic": "claude-sonnet-5-5", "gemini": "gemini-flash-latest"}
LLM_MODEL = OLLAMA_MODEL if LLM_PROVIDER == "ollama" else (os.getenv("LLM_MODEL", "").strip() or DEFAULT_LLM_MODELS.get(LLM_PROVIDER, ""))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1500"))

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")
# All graph nodes carry this namespace, so the sample graph and tests never touch each other.
GRAPH_NAMESPACE = os.getenv("GRAPH_NAMESPACE", "edu_sample")
GRAPH_SEED_FILE = ROOT / "data" / "graph" / "sample_graph.cypher"

CHROMA_PATH = _path("CHROMA_PATH", "chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "educational_docs")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# Minimum cosine similarity for a passage to count as relevant. Empty = the value calibrated for the embedding model
# (see src/tools/rag_tool.py CALIBRATED_MIN_SIMILARITY and tests/test_rag_relevance.py); "0" turns the check off.
RAG_MIN_SIMILARITY = os.getenv("RAG_MIN_SIMILARITY", "").strip()
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))        # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))  # characters
MODEL_DIR = _path("MODEL_DIR", "models")  # holds oulad_early.joblib, oulad_midterm.joblib
DATA_DIR = ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"  # sample educational documents for the RAG tool
OULAD_DIR = DATA_DIR / "raw" / "oulad"
PROCESSED_DIR = DATA_DIR / "processed"
LOG_DIR = ROOT / "logs"
MAX_ITERATIONS = 5
