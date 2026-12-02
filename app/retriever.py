from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

import chromadb
import httpx
import numpy as np
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from app.config import settings

TOKEN_RE = re.compile(r"[a-zA-Z0-9_.\-%]+|[\u4e00-\u9fff]+")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# Collections that stay on legacy 2048-dim hashed embedder to preserve existing benchmarks
LEGACY_HASHED_COLLECTIONS = {"sample_sop_kb"}


def _extract_features(text: str) -> list[str]:
    """Extract bilingual lexical features (CJK unigrams/bigrams/trigrams + EN tokens)."""
    text_lower = text.lower()
    features: list[str] = []
    for token in TOKEN_RE.findall(text_lower):
        if CJK_RE.search(token):
            n = len(token)
            if n == 1:
                features.append(f"c1:{token}")
            else:
                for i in range(n):
                    features.append(f"c1:{token[i]}")
                for i in range(n - 1):
                    bg = f"c2:{token[i:i+2]}"
                    features.append(bg)
                    features.append(bg)
                for i in range(n - 2):
                    tg = f"c3:{token[i:i+3]}"
                    features.append(tg)
                    features.append(tg)
        else:
            if len(token) >= 2:
                features.append(f"en:{token}")
                features.append(f"en:{token}")
            else:
                features.append(f"en:{token}")
    return features


class BilingualHashedEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic 2048-dim bilingual lexical hashed embedder (zero external model)."""

    def __init__(self, dim: int = 2048) -> None:
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        vectors: list[list[float]] = []
        for doc in input:
            vec = np.zeros(self.dim, dtype=np.float32)
            feats = _extract_features(doc)
            if feats:
                counts: dict[str, int] = {}
                for f in feats:
                    counts[f] = counts.get(f, 0) + 1
                for feat, cnt in counts.items():
                    weight = 1.0 + math.log(cnt)
                    h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                    idx = int.from_bytes(h[:4], "little") % self.dim
                    sign = 1.0 if (h[4] & 1) == 0 else -1.0
                    vec[idx] += sign * weight
                norm = float(np.linalg.norm(vec))
                if norm > 0.0:
                    vec /= norm
            vectors.append(vec.tolist())
        return vectors


class OllamaBgeM3EmbeddingFunction(EmbeddingFunction[Documents]):
    """
    Cross-lingual neural dense embedder via local Ollama (`bge-m3`, 1024-dim).
    Uses trust_env=False to bypass system proxy on 127.0.0.1:11434.
    """

    def __init__(
        self,
        base_url: str = settings.ollama_base_url,
        model: str = settings.ollama_embed_model,
        batch_size: int = 32,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.batch_size = batch_size

    def __call__(self, input: Documents) -> Embeddings:
        texts = [str(t) for t in input]
        if not texts:
            return []
        all_vecs: list[list[float]] = []
        url = f"{self.base_url}/api/embed"
        with httpx.Client(trust_env=False, timeout=180.0) as client:
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                resp = client.post(
                    url,
                    json={"model": self.model, "input": batch, "truncate": True},
                )
                resp.raise_for_status()
                data = resp.json()
                embs = data.get("embeddings") or []
                for emb in embs:
                    arr = np.asarray(emb, dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm > 0.0:
                        arr /= norm
                    all_vecs.append(arr.tolist())
        return all_vecs


class ChromaRetriever:
    def __init__(self, persist_dir: Path, default_collection: str) -> None:
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.default_collection = default_collection
        self.hashed_ef = BilingualHashedEmbeddingFunction(dim=2048)
        self.bge_m3_ef = OllamaBgeM3EmbeddingFunction(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embed_model,
        )
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collections: dict[str, Any] = {}
        self.get_collection(self.default_collection)

    def _resolve_name(self, collection: str | None) -> str:
        name = (collection or self.default_collection).strip()
        return name or self.default_collection

    def _select_embedding_fn(self, name: str) -> tuple[str, EmbeddingFunction[Documents]]:
        if name in LEGACY_HASHED_COLLECTIONS:
            return "bilingual_hashed_2048", self.hashed_ef
        return f"ollama:{settings.ollama_embed_model}", self.bge_m3_ef

    def get_collection(self, collection: str | None = None):
        name = self._resolve_name(collection)
        if name not in self._collections:
            _, ef = self._select_embedding_fn(name)
            self._collections[name] = self.client.get_or_create_collection(
                name=name,
                embedding_function=ef,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[name]

    def list_collections(self) -> list[dict[str, Any]]:
        cols = self.client.list_collections()
        out: list[dict[str, Any]] = []
        for c in cols:
            cname = c.name if hasattr(c, "name") else str(c)
            ef_name, _ = self._select_embedding_fn(cname)
            col_obj = self.get_collection(cname)
            out.append(
                {
                    "collection": cname,
                    "embedder": ef_name,
                    "total_chunks": col_obj.count(),
                }
            )
        return sorted(out, key=lambda x: x["collection"])

    def reset(self, collection: str | None = None) -> None:
        name = self._resolve_name(collection)
        try:
            self.client.delete_collection(name=name)
        except Exception:
            pass
        self._collections.pop(name, None)
        self.get_collection(name)

    def upsert_chunks(
        self, chunks: list[dict[str, Any]], collection: str | None = None
    ) -> int:
        if not chunks:
            return 0
        col = self.get_collection(collection)
        ids = [c["chunk_id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {
                "source_file": c["source_file"],
                "section": c["section"],
                "chunk_id": c["chunk_id"],
                "text": c["text"],
            }
            for c in chunks
        ]
        # Upsert in batches of 64 so bge-m3 embedding progress stays smooth
        batch_size = 64
        for i in range(0, len(ids), batch_size):
            col.upsert(
                ids=ids[i : i + batch_size],
                documents=documents[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )
        return len(chunks)

    def query(
        self, query_text: str, top_k: int = 5, collection: str | None = None
    ) -> list[dict[str, Any]]:
        col = self.get_collection(collection)
        total = col.count()
        if total == 0:
            return []
        k = min(top_k, total)
        res = col.query(
            query_texts=[query_text],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            results.append(
                {
                    "chunk_id": meta.get("chunk_id", cid),
                    "source_file": meta.get("source_file", "unknown"),
                    "section": meta.get("section", "Overview"),
                    "text": meta.get("text", doc),
                    "score": round(sim, 4),
                }
            )
        results.sort(key=lambda x: x["score"], reverse=True)
        return results

    def stats(self, collection: str | None = None) -> dict[str, Any]:
        name = self._resolve_name(collection)
        ef_name, _ = self._select_embedding_fn(name)
        col = self.get_collection(name)
        count = col.count()
        sources: set[str] = set()
        if count > 0:
            peek = col.get(include=["metadatas"])
            for meta in peek.get("metadatas") or []:
                if meta and "source_file" in meta:
                    sources.add(str(meta["source_file"]))
        return {
            "collection": name,
            "embedder": ef_name,
            "persist_dir": str(self.persist_dir),
            "total_chunks": count,
            "sources": sorted(sources),
        }
