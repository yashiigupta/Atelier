"""
Persisted visual catalog index — the core of our OWN reverse-image search.

Stores an L2-normalized image embedding per catalog product plus that product's
metadata, so a query-crop embedding can be matched to real purchasable products
by nearest-neighbour (cosine == inner product on normalized vectors).

Backend:
- FAISS (IndexFlatIP) when `faiss` is installed — fast and exact.
- Pure-NumPy cosine fallback otherwise — zero extra deps, fine to ~50k items.
Either way the on-disk format is identical, so the backend can change without a
rebuild:
    <dir>/embeddings.npy   float32, shape (N, D), L2-normalized
    <dir>/meta.jsonl       one product metadata JSON per line, row-aligned
    <dir>/manifest.json    {model_id, dim, count, backend, built_at}

The manifest records which embedding model produced the vectors; querying with a
different model is meaningless, so callers should check `manifest['model_id']`.
"""

import json
import os
import time
from typing import List, Optional, Tuple, Dict, Any

import numpy as np

EMB_FILE = "embeddings.npy"
META_FILE = "meta.jsonl"
MANIFEST_FILE = "manifest.json"


def _faiss():
    try:
        import faiss  # type: ignore
        return faiss
    except Exception:
        return None


class CatalogIndex:
    def __init__(self, dim: Optional[int] = None, model_id: Optional[str] = None):
        self.dim = dim
        self.model_id = model_id
        self._vectors: Optional[np.ndarray] = None   # (N, D) float32, normalized
        self._meta: List[Dict[str, Any]] = []
        self._faiss_index = None                      # built lazily for search

    # ------------------------------------------------------------------ #
    # Build
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize(mat: np.ndarray) -> np.ndarray:
        mat = mat.astype(np.float32, copy=False)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    def add(self, vectors: List[List[float]], metas: List[Dict[str, Any]]):
        """Append embedding vectors and their aligned product metadata."""
        if not vectors:
            return
        mat = self._normalize(np.asarray(vectors, dtype=np.float32))
        if self.dim is None:
            self.dim = mat.shape[1]
        elif mat.shape[1] != self.dim:
            raise ValueError(f"vector dim {mat.shape[1]} != index dim {self.dim}")
        self._vectors = mat if self._vectors is None else np.vstack([self._vectors, mat])
        self._meta.extend(metas)
        self._faiss_index = None  # invalidate; rebuilt on next search

    def count(self) -> int:
        return len(self._meta)

    def existing_urls(self) -> set:
        """Canonical product URLs already in the index (for incremental refresh
        dedupe)."""
        return {(m.get("url", "") or "").split("?")[0] for m in self._meta if m.get("url")}

    # ------------------------------------------------------------------ #
    # Search
    # ------------------------------------------------------------------ #
    def _ensure_search_backend(self):
        if self._vectors is None or len(self._meta) == 0:
            return
        faiss = _faiss()
        if faiss is not None and self._faiss_index is None:
            index = faiss.IndexFlatIP(self.dim)
            index.add(self._vectors)
            self._faiss_index = index

    def search(self, query_vec: List[float], k: int = 40) -> List[Tuple[int, float]]:
        """Return up to k (row_index, cosine_similarity) pairs, best first."""
        if self._vectors is None or len(self._meta) == 0:
            return []
        q = self._normalize(np.asarray([query_vec], dtype=np.float32))
        k = min(k, len(self._meta))
        self._ensure_search_backend()
        if self._faiss_index is not None:
            sims, idxs = self._faiss_index.search(q, k)
            return [(int(i), float(s)) for i, s in zip(idxs[0], sims[0]) if i >= 0]
        # NumPy fallback: cosine == dot on normalized vectors
        sims = (self._vectors @ q[0])
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]

    def meta_at(self, idx: int) -> Dict[str, Any]:
        return self._meta[idx]

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, dir_path: str):
        os.makedirs(dir_path, exist_ok=True)
        if self._vectors is None:
            raise ValueError("nothing to save (index is empty)")
        np.save(os.path.join(dir_path, EMB_FILE), self._vectors)
        with open(os.path.join(dir_path, META_FILE), "w") as f:
            for m in self._meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        manifest = {
            "model_id": self.model_id,
            "dim": self.dim,
            "count": self.count(),
            "backend": "faiss" if _faiss() is not None else "numpy",
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with open(os.path.join(dir_path, MANIFEST_FILE), "w") as f:
            json.dump(manifest, f, indent=2)

    @classmethod
    def load(cls, dir_path: str) -> Optional["CatalogIndex"]:
        emb_path = os.path.join(dir_path, EMB_FILE)
        meta_path = os.path.join(dir_path, META_FILE)
        man_path = os.path.join(dir_path, MANIFEST_FILE)
        if not (os.path.exists(emb_path) and os.path.exists(meta_path)):
            return None
        manifest = {}
        if os.path.exists(man_path):
            try:
                with open(man_path) as f:
                    manifest = json.load(f)
            except Exception:
                manifest = {}
        idx = cls(dim=manifest.get("dim"), model_id=manifest.get("model_id"))
        idx._vectors = np.load(emb_path).astype(np.float32, copy=False)
        idx.dim = idx._vectors.shape[1]
        with open(meta_path) as f:
            idx._meta = [json.loads(line) for line in f if line.strip()]
        if len(idx._meta) != idx._vectors.shape[0]:
            raise ValueError(
                f"index corrupt: {idx._vectors.shape[0]} vectors vs {len(idx._meta)} metadata rows"
            )
        return idx

    @staticmethod
    def manifest(dir_path: str) -> Optional[Dict[str, Any]]:
        p = os.path.join(dir_path, MANIFEST_FILE)
        if not os.path.exists(p):
            return None
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            return None
