"""Central config. Tune these knobs to change behavior across the system."""
import os
from dotenv import load_dotenv

load_dotenv()

# ---- Ollama ----
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# ---- Models ----
# Generator: handles chat. `llama3` is Llama 3 8B by default.
# Bump to `llama3:70b` (or `llama3.1`, `llama3.3`) if you have it pulled.
GENERATOR_MODEL = os.getenv("GENERATOR_MODEL", "llama3")
# Judge: scores evals. A stronger model = more trustworthy scores.
# Use `llama3:70b` here if you can run it — 8B as judge is workable but noisier.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "llama3")

# ---- Embeddings ----
# BGE-small is open, fast, and strong for its size.
# Swap to "BAAI/bge-base-en-v1.5" for higher quality at ~2x cost.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# ---- Retrieval ----
TOP_K = 5
MAX_CORPUS_DOCS = 3000  # Cap on docs to index. None = all 7k. Lower = faster ingest.

# ---- Eval ----
EVAL_N = 30          # How many queries to evaluate by default
EVAL_PARALLEL = 2    # Concurrent calls to Ollama. Local inference is GPU-bound;
                     # raise only if `OLLAMA_NUM_PARALLEL` is set on the server.

# ---- Dataset ----
DATASET = "virattt/financial-qa-10K"

# ---- Paths ----
INDEX_DIR = "index"
DATA_DIR = "data"
EVAL_RESULTS = os.path.join(DATA_DIR, "eval_results.json")