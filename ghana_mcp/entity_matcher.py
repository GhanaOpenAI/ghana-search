"""Semantic entity matcher for Ghana Search.

Embeds the named-entity glossary (keywords/phrases only) and retrieves the
top-k matching entities for a raw user query. Content bodies are NOT embedded;
only entity phrases (+ short descriptions for embedding quality) are indexed.

Runtime:
- Loads a finetuned SentenceTransformer/transformer encoder (default local path
  ghana_mcp/models/entity-encoder, override with GHANA_ENTITY_MODEL).
- Loads a precomputed embedding matrix for the entity glossary (entity_embeddings.npz).
- Encodes the user query and returns top-k entities by cosine similarity.

If model/index are unavailable, callers should fall back to lexical matching.
"""
from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

import numpy as np

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "entity-encoder")
DEFAULT_INDEX_PATH = os.path.join(os.path.dirname(__file__), "data", "entity_embeddings.npz")
DEFAULT_ENTITIES_DB = os.path.join(os.path.dirname(__file__), "data", "entity_definitions.db")


@dataclass
class EntityMatch:
    phrase: str
    norm_phrase: str
    description: str
    count: int
    score: float


class EntityMatcher:
    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        index_path: str = DEFAULT_INDEX_PATH,
        db_path: str = DEFAULT_ENTITIES_DB,
    ):
        self.model_name_or_path = model_name_or_path or os.environ.get("GHANA_ENTITY_MODEL", DEFAULT_MODEL_DIR)
        self.index_path = index_path
        self.db_path = db_path
        self._model = None
        self._embeddings = None  # float32 normalized matrix [N, D]
        self._phrases: List[str] = []
        self._norm_phrases: List[str] = []
        self._descriptions: List[str] = []
        self._counts: List[int] = []
        self._loaded = False
        self._load_error: Optional[str] = None

    @property
    def available(self) -> bool:
        return os.path.exists(self.index_path) and (
            os.path.isdir(self.model_name_or_path) or bool(self.model_name_or_path)
        )

    def _load_model(self):
        if self._model is not None:
            return self._model
        # Prefer sentence-transformers; fall back to transformers mean-pooling.
        try:
            from sentence_transformers import SentenceTransformer
            self._model = ("st", SentenceTransformer(self.model_name_or_path, device="cpu"))
            return self._model
        except Exception:
            pass
        try:
            import torch
            from transformers import AutoTokenizer, AutoModel
            tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
            model = AutoModel.from_pretrained(self.model_name_or_path)
            model.eval()
            self._model = ("hf", tokenizer, model)
            return self._model
        except Exception as e:
            self._load_error = str(e)
            raise

    def _encode(self, texts: List[str]) -> np.ndarray:
        model = self._load_model()
        if model[0] == "st":
            vecs = model[1].encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vecs, dtype=np.float32)
        # HF mean pooling
        import torch
        _, tokenizer, hf_model = model
        with torch.no_grad():
            batch = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
            out = hf_model(**batch)
            token_emb = out.last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).expand(token_emb.size()).float()
            summed = (token_emb * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            vecs = (summed / counts).cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    def load(self) -> bool:
        if self._loaded:
            return True
        if not os.path.exists(self.index_path):
            self._load_error = f"index not found: {self.index_path}"
            return False
        try:
            data = np.load(self.index_path, allow_pickle=True)
            emb = data["embeddings"].astype(np.float32)
            # normalize defensively
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._embeddings = emb / norms
            self._phrases = data["phrases"].tolist()
            self._norm_phrases = data["norm_phrases"].tolist()
            self._descriptions = data["descriptions"].tolist()
            self._counts = data["counts"].tolist()
            self._loaded = True
            return True
        except Exception as e:
            self._load_error = str(e)
            return False

    def match(self, query: str, top_k: int = 5, min_score: float = 0.25) -> List[EntityMatch]:
        if not query or not query.strip():
            return []
        if not self.load():
            return []
        try:
            q = self._encode([query.strip()])[0]
        except Exception as e:
            self._load_error = str(e)
            return []
        scores = self._embeddings @ q
        k = min(top_k, len(scores))
        if k <= 0:
            return []
        # argpartition for speed
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        out: List[EntityMatch] = []
        seen = set()
        for i in idx:
            score = float(scores[i])
            if score < min_score:
                continue
            norm = self._norm_phrases[i]
            if norm in seen:
                continue
            seen.add(norm)
            out.append(EntityMatch(
                phrase=self._phrases[i],
                norm_phrase=norm,
                description=self._descriptions[i],
                count=int(self._counts[i]),
                score=score,
            ))
        return out

    def match_phrases(self, query: str, top_k: int = 5, min_score: float = 0.25) -> List[str]:
        return [m.phrase for m in self.match(query, top_k=top_k, min_score=min_score)]

    def status(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "loaded": self._loaded,
            "model": self.model_name_or_path,
            "index_path": self.index_path,
            "entities_indexed": len(self._phrases),
            "error": self._load_error,
        }


# Singleton
entity_matcher = EntityMatcher()
