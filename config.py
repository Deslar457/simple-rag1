from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"                # put the incident CSV (or .zip) here
STORE_DIR = BASE_DIR / "store"
DB_PATH = STORE_DIR / "incidents.db"        # all rows, for SQL
VECTORS_PATH = STORE_DIR / "vectors.npy"    # narrative embeddings
IDS_PATH = STORE_DIR / "vector_ids.npy"     # row_id for each embedding
TABLE = "incidents"

CHAT_MODEL = "qwen2.5:3b"
EMBED_MODEL = "nomic-embed-text"
TOP_K = 5
