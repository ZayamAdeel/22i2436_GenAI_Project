"""Central configuration. Override any value with an environment variable."""
import os


def _env(name, default, cast=str):
    v = os.environ.get(name)
    return cast(v) if v is not None else default


# --- LLM (Ollama) -----------------------------------------------------------
# Sized for an 8 GB RAM laptop: a 3B instruct model (~2 GB at 4-bit) + a small
# embedding model. If you later get more RAM/VRAM, change OLLAMA_MODEL only,
# e.g. "qwen2.5:7b-instruct".
OLLAMA_HOST = _env("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = _env("OLLAMA_MODEL", "qwen2.5:3b-instruct")
OLLAMA_EMBED_MODEL = _env("OLLAMA_EMBED_MODEL", "nomic-embed-text")
# Ollama's default context can silently truncate prompts. Set it explicitly.
# Keep modest on 8 GB RAM: the KV cache grows with this value.
OLLAMA_NUM_CTX = _env("OLLAMA_NUM_CTX", 4096, int)
OLLAMA_TIMEOUT_S = _env("OLLAMA_TIMEOUT_S", 300, int)
LLM_TEMPERATURE = 0.0

# --- Parsing / OCR ------------------------------------------------------------
LOW_TEXT_CHARS = 30          # a page with fewer characters is treated as image-only
OCR_ENABLED = _env("TENDERLENS_OCR", "1") == "1"   # used only if tesseract is installed
OCR_DPI = 200
SCAN_INK_PCT = 0.8           # ink coverage above which a text-less page is a scan, not blank

# --- Chunking -------------------------------------------------------------------
CHUNK_CHARS = 800
CHUNK_OVERLAP = 150

# --- Retrieval --------------------------------------------------------------------
TOP_K = 5                    # passages sent to the LLM (small context => keep low)
MIN_QUERY_COVERAGE = 0.6     # share of query keywords the best passage must contain, else abstain
MIN_COSINE = 0.55            # (embeddings on) a passage with cosine >= this also counts as relevant
USE_EMBEDDINGS = _env("TENDERLENS_EMBEDDINGS", "1") == "1"

# --- Validation ---------------------------------------------------------------------
QUOTE_MATCH_MIN = 0.85       # fuzzy ratio for an evidence quote to count as verified
