import sys
from app import config
from app.catalog import Catalog, VectorIndex

if __name__ == "__main__":
    if not config.GEMINI_API_KEY or config.GEMINI_API_KEY == "your_key_here":
        print("[warn] GEMINI_API_KEY not set. Skipping index pre-build (index will be built lazily at runtime).")
        sys.exit(0)

    try:
        catalog = Catalog()
        print(f"Loaded {len(catalog.items)} catalog items")
        index = VectorIndex(catalog)
        print(f"Index built/loaded with {index.index.ntotal} vectors at {index.index_dir}")
    except Exception as e:
        print(f"[warn] Index build failed: {e}. Index will be built lazily at runtime.")
        sys.exit(0)
