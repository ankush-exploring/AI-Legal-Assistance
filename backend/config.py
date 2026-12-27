import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "faiss_index"
MANIFEST_PATH = INDEX_DIR / "manifest.json"

# Ensure storage directories exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# Groq API Settings (Primary LLM)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# Gemini API Settings (Fallback LLM)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Embedding Settings (Local ONNX FastEmbed)
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))

# Hybrid RAG Settings (Dense FAISS + Sparse BM25 + Reciprocal Rank Fusion)
HYBRID_ENABLED = os.getenv("HYBRID_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
RRF_K = int(os.getenv("RRF_K", "60"))

# AI Security & Guardrail Settings (lightweight, zero-cost local checks)
MIN_SIMILARITY_THRESHOLD = float(os.getenv("MIN_SIMILARITY_THRESHOLD", "0.52"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "15"))
PII_REDACTION_ENABLED = os.getenv("PII_REDACTION_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
