import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

CATALOG_PATH = os.path.join(BASE_DIR, os.getenv("CATALOG_PATH", "data/catalog.json"))
INDEX_DIR = os.path.join(BASE_DIR, os.getenv("INDEX_DIR", "data/index"))

TOP_K = int(os.getenv("TOP_K", "10"))
MAX_CLARIFYING_USER_TURNS = int(os.getenv("MAX_CLARIFYING_USER_TURNS", "3"))
MAX_TOTAL_TURNS = 8  # matches the evaluator's hard cap
