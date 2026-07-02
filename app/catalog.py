"""
Loads the scraped SHL catalog and builds/loads a FAISS vector index over it.

Each catalog item is embedded as a single text blob (name + description +
test type + job levels) using SentenceTransformers. Index is cosine
similarity via a normalized IndexFlatIP, which is exact (no ANN error) and
plenty fast for a few hundred to a few thousand items.
"""
from __future__ import annotations

import json
import os
from typing import List

import faiss
import numpy as np

from app import config
from app.schemas import CatalogItem

TEST_TYPE_LABELS = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behaviour",
    "S": "Simulations",
}


def _item_to_text(item: CatalogItem) -> str:
    parts = [
        item.name,
        item.description,
        f"Test type: {', '.join(TEST_TYPE_LABELS.get(c, c) for c in item.test_type)}",
        f"Job levels: {', '.join(item.job_levels)}",
    ]
    return "\n".join(p for p in parts if p)


class Catalog:
    def __init__(self, path: str = config.CATALOG_PATH):
        self.path = path
        self.items: List[CatalogItem] = self._load(path)
        self.by_name = {self._norm(i.name): i for i in self.items}

    @staticmethod
    def _norm(s: str) -> str:
        return "".join(ch.lower() for ch in s if ch.isalnum())

    @staticmethod
    def _load(path: str) -> List[CatalogItem]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Catalog file not found at {path}. Run scraper/scrape_shl.py first, "
                f"or use the seed data/catalog.json shipped with this repo."
            )
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return [CatalogItem(**row) for row in raw]

    def find_by_name_fuzzy(self, name: str) -> CatalogItem | None:
        """Cheap fuzzy lookup used by the 'compare' behavior to resolve
        assessment names mentioned in free text (e.g. 'OPQ' -> 'OPQ32r')."""
        norm_query = self._norm(name)
        if not norm_query:
            return None
        # exact / substring match first
        for norm_name, item in self.by_name.items():
            if norm_query == norm_name or norm_query in norm_name or norm_name in norm_query:
                return item
        return None


class VectorIndex:
    """Wraps a SentenceTransformer encoder + FAISS IndexFlatIP over the catalog."""

    def __init__(self, catalog: Catalog, index_dir: str = config.INDEX_DIR):
        from sentence_transformers import SentenceTransformer
        self.catalog = catalog
        self.index_dir = index_dir
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.index = self._build_or_load()

    def _vectors_path(self) -> str:
        return os.path.join(self.index_dir, "vectors.npy")

    def _faiss_path(self) -> str:
        return os.path.join(self.index_dir, "catalog.faiss")

    def _meta_path(self) -> str:
        return os.path.join(self.index_dir, "meta.json")

    def _build_or_load(self) -> faiss.Index:
        os.makedirs(self.index_dir, exist_ok=True)

        # Rebuild if there's no cached index, or the catalog changed size
        # (cheap staleness check good enough for this assignment's scale).
        stale = True
        if os.path.exists(self._faiss_path()) and os.path.exists(self._meta_path()):
            with open(self._meta_path(), "r") as f:
                meta = json.load(f)
            stale = meta.get("n_items") != len(self.catalog.items)

        if not stale:
            return faiss.read_index(self._faiss_path())

        texts = [_item_to_text(item) for item in self.catalog.items]
        embeddings = self.model.encode(
            texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True
        ).astype("float32")

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        faiss.write_index(index, self._faiss_path())
        np.save(self._vectors_path(), embeddings)
        with open(self._meta_path(), "w") as f:
            json.dump({"n_items": len(self.catalog.items)}, f)

        return index

    def search(self, query: str, k: int = config.TOP_K) -> List[tuple[CatalogItem, float]]:
        if not self.catalog.items:
            return []
        k = min(k, len(self.catalog.items))
        q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        scores, idxs = self.index.search(q, k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            results.append((self.catalog.items[idx], float(score)))
        return results
