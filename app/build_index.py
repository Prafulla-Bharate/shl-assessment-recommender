"""Run this after re-scraping the catalog to (re)build the FAISS index.
The API also builds it lazily on first startup, but doing it ahead of time
avoids a slow cold start in production.

    python -m app.build_index
"""
from app.catalog import Catalog, VectorIndex

if __name__ == "__main__":
    catalog = Catalog()
    print(f"Loaded {len(catalog.items)} catalog items")
    index = VectorIndex(catalog)
    print(f"Index built/loaded with {index.index.ntotal} vectors at {index.index_dir}")
