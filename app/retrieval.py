"""
Retrieval layer — Milestone 2.

Design decisions:
- Uses FAISS (IndexFlatIP with normalized embeddings = cosine similarity) rather than
  Chroma because: (a) lower dependency footprint, (b) no external server needed,
  (c) faster for our catalog size (~367 items), (d) easy to serialize to disk.
- Embedding model: sentence-transformers/all-MiniLM-L6-v2 (local, fast, ~80MB).
- Index is built once at module load / service startup and kept in memory.
- Hard filters are applied AFTER semantic top-30 retrieval (not before) to avoid
  filtering out all candidates when constraints are very tight.
"""

import json
import sqlite3
import re
import os
import numpy as np
import faiss
from pathlib import Path
from dataclasses import dataclass, field
from sentence_transformers import SentenceTransformer

# ---------- Paths ----------
PROJECT_ROOT = Path(__file__).parent.parent
CATALOG_JSON = PROJECT_ROOT / "data" / "processed" / "catalog.json"
CATALOG_DB = PROJECT_ROOT / "data" / "processed" / "catalog.db"
INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "faiss_index.bin"
EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "processed" / "embeddings.npy"

# ---------- Data model ----------
@dataclass
class AssessmentRow:
    entity_id: str
    name: str
    url: str
    description: str
    keys: list[str]
    test_type_code: str
    duration_minutes: int | None
    duration_raw: str
    job_levels: list[str]
    languages: list[str]
    remote: str
    adaptive: str
    score: float = 0.0  # semantic similarity score

    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "name": self.name,
            "url": self.url,
            "description": self.description,
            "keys": self.keys,
            "test_type_code": self.test_type_code,
            "duration_minutes": self.duration_minutes,
            "duration_raw": self.duration_raw,
            "job_levels": self.job_levels,
            "languages": self.languages,
            "remote": self.remote,
            "adaptive": self.adaptive,
            "score": self.score,
        }


class RetrievalIndex:
    """FAISS-based semantic retrieval index over the SHL catalog."""

    def __init__(self):
        self.model: SentenceTransformer | None = None
        self.index: faiss.IndexFlatIP | None = None
        self.catalog: list[AssessmentRow] = []
        self._loaded = False

    def load(self):
        """Build or load the retrieval index. Call once at startup."""
        if self._loaded:
            return

        # Load catalog
        with open(CATALOG_JSON, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self.catalog = []
        for item in raw:
            self.catalog.append(AssessmentRow(
                entity_id=item["entity_id"],
                name=item["name"],
                url=item["url"],
                description=item.get("description", ""),
                keys=item.get("keys", []),
                test_type_code=item.get("test_type_code", ""),
                duration_minutes=item.get("duration_minutes"),
                duration_raw=item.get("duration_raw", ""),
                job_levels=item.get("job_levels", []),
                languages=item.get("languages", []),
                remote=item.get("remote", ""),
                adaptive=item.get("adaptive", ""),
            ))

        # Load embedding model
        print("[Retrieval] Loading embedding model...")
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

        # Build or load embeddings
        if INDEX_PATH.exists() and EMBEDDINGS_PATH.exists():
            print("[Retrieval] Loading existing FAISS index...")
            self.index = faiss.read_index(str(INDEX_PATH))
        else:
            print("[Retrieval] Building FAISS index from scratch...")
            self._build_index()

        self._loaded = True
        print(f"[Retrieval] Index loaded with {len(self.catalog)} assessments")

    def _build_index(self):
        """Build FAISS index from catalog embeddings."""
        # Build text for each assessment: name + description + keys + job_levels
        texts = []
        for a in self.catalog:
            parts = [
                a.name,
                a.description,
                ", ".join(a.keys),
                ", ".join(a.job_levels),
            ]
            texts.append(" | ".join(parts))

        # Encode
        embeddings = self.model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype=np.float32)

        # Build FAISS index (Inner Product on normalized vectors = cosine similarity)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        # Save to disk
        faiss.write_index(self.index, str(INDEX_PATH))
        np.save(str(EMBEDDINGS_PATH), embeddings)
        print(f"[Retrieval] Saved FAISS index ({dim}D, {len(texts)} vectors)")

    def retrieve(
        self,
        query_text: str,
        hard_filters: dict | None = None,
        top_k: int = 15,
    ) -> list[AssessmentRow]:
        """
        Semantic retrieval with hard filters.
        
        1. Semantic top-30 retrieval
        2. Apply hard filters (languages, max_duration_minutes, job_levels, required_keys)
        3. Return top_k by semantic score
        
        hard_filters can include:
            - languages: list[str] — assessment must support ALL listed languages
            - max_duration_minutes: int — assessment duration must be <= this
            - job_levels: list[str] — assessment must support at least one of these
            - required_keys: list[str] — assessment keys must include at least one of these
        """
        if not self._loaded:
            raise RuntimeError("Index not loaded. Call load() first.")

        # Encode query
        query_emb = self.model.encode([query_text], normalize_embeddings=True)
        query_emb = np.array(query_emb, dtype=np.float32)

        # Search top-30
        semantic_k = min(30, len(self.catalog))
        scores, indices = self.index.search(query_emb, semantic_k)

        # Build candidate list with scores
        candidates = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            row = self.catalog[idx]
            row_copy = AssessmentRow(**{k: v for k, v in row.__dict__.items()})
            row_copy.score = float(score)
            candidates.append(row_copy)

        # Apply hard filters
        if hard_filters:
            candidates = self._apply_hard_filters(candidates, hard_filters)

        # Return top_k
        candidates.sort(key=lambda x: x.score, reverse=True)
        return candidates[:top_k]

    def _apply_hard_filters(
        self, candidates: list[AssessmentRow], filters: dict
    ) -> list[AssessmentRow]:
        """Apply programmatic hard constraints. Never left to the LLM."""
        result = []
        for c in candidates:
            # Language filter: must support ALL requested languages
            if "languages" in filters and filters["languages"]:
                req_langs = [l.lower() for l in filters["languages"]]
                avail_langs = [l.lower() for l in c.languages]
                if not all(
                    any(rl in al for al in avail_langs) for rl in req_langs
                ):
                    continue

            # Duration filter
            if "max_duration_minutes" in filters and filters["max_duration_minutes"]:
                if c.duration_minutes is not None:
                    if c.duration_minutes > filters["max_duration_minutes"]:
                        continue

            # Job level filter: must support at least one
            if "job_levels" in filters and filters["job_levels"]:
                req_levels = [jl.lower() for jl in filters["job_levels"]]
                avail_levels = [jl.lower() for jl in c.job_levels]
                if not any(
                    any(rl in al for al in avail_levels) for rl in req_levels
                ):
                    continue

            # Required keys filter: must include at least one
            if "required_keys" in filters and filters["required_keys"]:
                req_keys = [k.lower() for k in filters["required_keys"]]
                avail_keys = [k.lower() for k in c.keys]
                if not any(
                    any(rk in ak for ak in avail_keys) for rk in req_keys
                ):
                    continue

            result.append(c)
        return result

    def lookup_by_name(self, name: str) -> AssessmentRow | None:
        """Lookup by name — tries exact match first, then substring match.
        For comparison flow."""
        name_lower = name.lower().strip()
        # Exact match first
        for row in self.catalog:
            if row.name.lower().strip() == name_lower:
                return row
        # Substring match (e.g. 'OPQ32r' matches 'Occupational Personality Questionnaire OPQ32r')
        for row in self.catalog:
            if name_lower in row.name.lower():
                return row
        return None

    def lookup_by_entity_id(self, entity_id: str) -> AssessmentRow | None:
        """Exact lookup by entity_id. For comparison flow."""
        for row in self.catalog:
            if row.entity_id == entity_id:
                return row
        return None

    def lookup_by_url(self, url: str) -> AssessmentRow | None:
        """Exact lookup by URL. For guardrail validation."""
        for row in self.catalog:
            if row.url == url:
                return row
        return None

    def get_all_urls(self) -> set[str]:
        """Return all valid URLs in the catalog."""
        return {row.url for row in self.catalog}


# Module-level singleton
_index = RetrievalIndex()


def get_index() -> RetrievalIndex:
    """Get the module-level retrieval index singleton."""
    return _index


def retrieve(
    query_text: str,
    hard_filters: dict | None = None,
    top_k: int = 15,
) -> list[AssessmentRow]:
    """Convenience wrapper around the singleton index's retrieve method."""
    return _index.retrieve(query_text, hard_filters, top_k)


def lookup_by_name(name: str) -> AssessmentRow | None:
    """Convenience wrapper for name lookup."""
    return _index.lookup_by_name(name)


def lookup_by_entity_id(entity_id: str) -> AssessmentRow | None:
    """Convenience wrapper for entity_id lookup."""
    return _index.lookup_by_entity_id(entity_id)
