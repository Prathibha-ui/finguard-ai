"""ChromaDB RAG retriever for FinGuard AI fraud investigation rules (Phase 3).

Uses a tiny local TF-IDF embedding function (via scikit-learn, already in the
approved stack) inside ChromaDB so rule retrieval is fast, deterministic,
free of extra model downloads, and immune to Chroma's default ONNX/tokenizers
version mismatch on newer Python versions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import BASE_DIR

DEFAULT_RULES_PATH = BASE_DIR / "data" / "fraud_rules.json"
DEFAULT_COLLECTION_NAME = "finguard_fraud_rules"


def load_fraud_rules(rules_path: Path | None = None) -> list[dict[str, str]]:
    """Load the curated fraud rules JSON file."""
    path = Path(rules_path or DEFAULT_RULES_PATH)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class _TfidfEmbeddingFunction:
    """Chroma-compatible embedding function backed by scikit-learn TF-IDF."""

    def __init__(self, corpus: list[str]) -> None:
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._vectorizer.fit(corpus)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        mat = self._vectorizer.transform(texts).toarray()
        return mat.tolist()

    def __call__(self, input: list[str]) -> list[list[float]]:
        return self._encode(list(input))

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self._encode(list(input))

    def embed_documents(self, input: list[str]) -> list[list[float]]:
        return self._encode(list(input))

    def name(self) -> str:
        return "sklearn_tfidf"


class FraudRulesRetriever:
    """Small wrapper around a local Chroma collection of fraud rules."""

    def __init__(
        self,
        rules_path: Path | None = None,
        persist_dir: Path | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        import chromadb

        self.rules = load_fraud_rules(rules_path)
        documents = [f"{r['title']}. Category: {r['category']}. {r['text']}" for r in self.rules]
        self._embedder = _TfidfEmbeddingFunction(documents)

        if persist_dir is not None:
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_dir))
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        if self._collection.count() == 0:
            self._collection.upsert(
                ids=[r["rule_id"] for r in self.rules],
                documents=documents,
                embeddings=self._embedder(documents),
                metadatas=[
                    {
                        "rule_id": r["rule_id"],
                        "title": r["title"],
                        "category": r["category"],
                    }
                    for r in self.rules
                ],
            )

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve the top_k most relevant fraud rules for a query string."""
        k = max(1, min(int(top_k), len(self.rules)))
        q_emb = self._embedder([query])
        result = self._collection.query(query_embeddings=q_emb, n_results=k)

        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]

        matches: list[dict[str, Any]] = []
        for rule_id, doc, meta, dist in zip(ids, docs, metas, dists):
            matches.append(
                {
                    "rule_id": rule_id,
                    "title": meta.get("title", ""),
                    "category": meta.get("category", ""),
                    "text": doc,
                    "distance": round(float(dist), 4),
                }
            )
        return matches
