import os
from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
DATA_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
FAISS_INDEX_PATH = "embeddings/faiss_index"

# --- Chunking ---
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# --- Retrieval ---
TOP_K = 5

# --- Models ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # free, runs locally
LLM_MODEL = "gemini-2.5-flash"    # free tier: 1500 requests/day

# --- API Keys ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")