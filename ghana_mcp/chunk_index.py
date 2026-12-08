"""Offline chunk-vector index for Ghana Search.

Embeds corpus/content chunks with Model2Vec (potion-retrieval-32M) and stores:
- chunk_index.npz: float16 embeddings (N, D) + doc_ids (N,)
- chunk_index_meta.db: sqlite metadata for docs/chunks

No web calls at query time.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ghana_mcp.providers.base import SearchResult

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DEFAULT_CORPUS_PATH = os.path.join(DATA_DIR, "ghana_search_corpus.jsonl")
DEFAULT_INDEX_NPZ = os.path.join(DATA_DIR, "chunk_index.npz")
DEFAULT_META_DB = os.path.join(DATA_DIR, "chunk_index_meta.db")
DEFAULT_MODEL = os.environ.get("GHANA_SEARCH_EMBED_MODEL", "minishlab/potion-retrieval-32M")
HF_INDEX_REPO = os.environ.get("GHANA_SEARCH_INDEX_REPO", "ghanaopenai/ghana-search-index")
HF_INDEX_FILES = ["chunk_index.npy", "chunk_index_ids.npz", "chunk_index_meta.db"]


def _norm_space(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def chunk_text(title: str, snippet: str, content: str, max_chars: int = 900, overlap: int = 120, max_chunks: int = 8) -> List[str]:
    base = (content or "").strip() or (snippet or "").strip() or (title or "").strip()
    if not base:
        return []
    text = _norm_space(base)
    prefix = (_norm_space(title) + ". ") if _norm_space(title) else ""
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n and len(chunks) < max_chunks:
        end = min(n, start + max_chars)
        if end < n:
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if cut >= int(max_chars * 0.55):
                end = start + cut + 1
        chunk = text[start:end].strip()
        if chunk:
            if len(chunks) == 0 and prefix and not chunk.lower().startswith(prefix[:30].lower()):
                chunk = (prefix + chunk).strip()
            chunks.append(chunk[:1200])
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    if not chunks and snippet:
        chunks = [(_norm_space(prefix + snippet))[:1200]]
    return chunks


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_meta_db(db_path: str = DEFAULT_META_DB) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS docs (
                doc_id INTEGER PRIMARY KEY,
                url TEXT,
                title TEXT,
                snippet TEXT,
                source TEXT,
                category TEXT,
                published_date TEXT,
                content TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id INTEGER PRIMARY KEY,
                doc_id INTEGER NOT NULL,
                chunk_text TEXT NOT NULL,
                FOREIGN KEY(doc_id) REFERENCES docs(doc_id)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_url ON docs(url);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_cat ON docs(category);")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            )
            """
        )


def _meta_set(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )


def _meta_get(db_path: str, key: str) -> Optional[str]:
    if not os.path.exists(db_path):
        return None
    with _connect(db_path) as conn:
        row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None


def iter_jsonl_docs(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                yield obj


def iter_local_records(include_corpus_jsonl: bool = True, corpus_path: str = DEFAULT_CORPUS_PATH) -> Iterable[Dict[str, Any]]:
    """Stream searchable records from local offline data sources (no web)."""
    seen = set()

    def emit(rec: Dict[str, Any]):
        url = (rec.get("url") or "").strip()
        title = _norm_space(rec.get("title") or "")
        content = _norm_space(rec.get("content") or rec.get("snippet") or "")
        key = url.rstrip("/") if url else f"title:{title.lower()}|{content[:120].lower()}"
        if not key or key in seen:
            return None
        if not (title or content):
            return None
        seen.add(key)
        rec = dict(rec)
        rec["url"] = url
        rec["title"] = title
        rec["content"] = content
        return rec

    # 1) Optional full corpus export (HF dataset downloaded locally)
    if include_corpus_jsonl and os.path.exists(corpus_path):
        for row in iter_jsonl_docs(corpus_path):
            r = emit({
                "url": row.get("url") or "",
                "title": row.get("title") or "",
                "snippet": row.get("snippet") or "",
                "content": row.get("content") or row.get("snippet") or "",
                "source": row.get("source") or "Ghana Search Corpus",
                "category": row.get("category") or "corpus",
                "published_date": row.get("published_date"),
            })
            if r:
                yield r

    # 2) Bundled offline seed
    seed_path = os.path.join(DATA_DIR, "offline_seed.jsonl")
    if os.path.exists(seed_path):
        for row in iter_jsonl_docs(seed_path):
            r = emit({
                "url": row.get("url") or "",
                "title": row.get("title") or "",
                "snippet": row.get("snippet") or "",
                "content": row.get("content") or row.get("snippet") or "",
                "source": row.get("source") or "Offline Seed",
                "category": row.get("category") or "seed",
                "published_date": row.get("published_date"),
            })
            if r:
                yield r

    # 3) Ghana agencies (local JSON)
    agencies_path = os.path.join(DATA_DIR, "ghana_agencies.json")
    if os.path.exists(agencies_path):
        try:
            agencies = json.load(open(agencies_path, "r", encoding="utf-8"))
            for a in agencies:
                name = a.get("name") or ""
                category = a.get("category") or "Public Service"
                parent = a.get("parent_ministry") or ""
                addr = a.get("address") or ""
                digital = a.get("digital_address") or ""
                website = a.get("website_url") or ""
                snippet = f"{category}. {parent}. {addr} {digital}".strip()
                content = f"{name}. {category}. Parent: {parent}. Address: {addr}. Digital address: {digital}. Website: {website}".strip()
                r = emit({
                    "url": website,
                    "title": name,
                    "snippet": snippet,
                    "content": content,
                    "source": "Ghana Government Agencies Directory",
                    "category": "public_services",
                    "published_date": None,
                })
                if r:
                    yield r
        except Exception:
            pass

    # 4) Entity definitions (local DB)
    ent_db = os.path.join(DATA_DIR, "entity_definitions.db")
    if os.path.exists(ent_db):
        try:
            con = sqlite3.connect(ent_db)
            cur = con.execute("SELECT phrase, description, count FROM entity_definitions")
            for phrase, desc, count in cur.fetchall():
                phrase = (phrase or "").strip()
                desc = (desc or "").strip()
                if not phrase or not desc:
                    continue
                r = emit({
                    "url": "",
                    "title": f"{phrase} (Ghanaian Entity Definition)",
                    "snippet": desc[:300],
                    "content": f"{phrase}. {desc}",
                    "source": "Ghana Named Entities",
                    "category": "named_entities",
                    "published_date": None,
                })
                if r:
                    yield r
            con.close()
        except Exception:
            pass

    # 5) Entity articles (local DB)
    art_db = os.path.join(DATA_DIR, "entity_articles.db")
    if os.path.exists(art_db):
        try:
            import zlib
            con = sqlite3.connect(art_db)
            cur = con.execute("SELECT norm_entity, article_blob FROM entity_articles")
            for norm_entity, blob in cur:
                if not blob:
                    continue
                try:
                    text = zlib.decompress(blob).decode("utf-8", errors="ignore")
                except Exception:
                    continue
                text = _norm_space(text)
                if len(text) < 80:
                    continue
                title = (norm_entity or "").replace("_", " ").strip() or "Ghana Entity"
                r = emit({
                    "url": f"ghana-entity://{norm_entity}",
                    "title": f"{title} (Ghana Encyclopedia Article)",
                    "snippet": text[:300],
                    "content": text,
                    "source": "Ghana Entity Encyclopedia (GhanaOpenAI)",
                    "category": "entity_articles",
                    "published_date": None,
                })
                if r:
                    yield r
            con.close()
        except Exception:
            pass


class ChunkIndex:
    def __init__(self, npz_path: str = DEFAULT_INDEX_NPZ, meta_db_path: str = DEFAULT_META_DB, model_name: str = DEFAULT_MODEL):
        self.npz_path = npz_path
        self.meta_db_path = meta_db_path
        self.model_name = model_name
        self._model = None
        self._emb = None  # float16 [N,D]
        self._doc_ids = None  # int32 [N]
        self._chunk_ids = None # int32 [N]

    @property
    def available(self) -> bool:
        emb_ok = os.path.exists(self.npz_path.replace(".npz", ".npy")) or os.path.exists(self.npz_path)
        return emb_ok and os.path.exists(self.meta_db_path)

    def _load(self) -> None:
        if self._emb is not None:
            return
        if not self.available:
            raise FileNotFoundError(f"Chunk index not found. Expected {self.npz_path} and {self.meta_db_path}")
        emb_path = self.npz_path.replace(".npz", ".npy")
        if os.path.exists(emb_path):
            self._emb = np.load(emb_path, mmap_mode="r")
        else:
            data = np.load(self.npz_path, allow_pickle=False)
            self._emb = data["embeddings"]
        ids_path = self.npz_path.replace(".npz", "_ids.npz")
        if os.path.exists(ids_path):
            ids = np.load(ids_path, allow_pickle=False)
            doc_ids = ids["doc_ids"]; chunk_ids = ids["chunk_ids"]
        else:
            data = np.load(self.npz_path, allow_pickle=False)
            doc_ids = data["doc_ids"]
            chunk_ids = data["chunk_ids"] if "chunk_ids" in data else np.arange(len(doc_ids), dtype=np.int32)
        self._doc_ids = np.asarray(doc_ids, dtype=np.int32)
        self._chunk_ids = np.asarray(chunk_ids, dtype=np.int32)

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        try:
            from model2vec import StaticModel
        except Exception as e:
            raise RuntimeError("model2vec is required for offline chunk search. Install with: pip install model2vec") from e
        self._model = StaticModel.from_pretrained(self.model_name)
        return self._model

    def encode_query(self, query: str) -> np.ndarray:
        model = self._ensure_model()
        v = np.asarray(model.encode([query]), dtype=np.float32)[0]
        n = np.linalg.norm(v) or 1.0
        return (v / n).astype(np.float32)

    def search(self, query: str, top_k: int = 50, categories: Optional[Sequence[str]] = None, candidate_pool: int = 400) -> List[SearchResult]:
        if not query or not query.strip():
            return []
        self._load()
        q = self.encode_query(query)
        emb = self._emb
        # cosine over normalized vectors; emb may be float16
        emb = self._emb
        qh = q.astype(np.float16)
        scores = (emb @ qh).astype(np.float32)
        pool = min(max(top_k * 20, candidate_pool, top_k), len(scores))
        idx = np.argpartition(-scores, pool - 1)[:pool]
        idx = idx[np.argsort(-scores[idx])]

        wanted_cats = set(categories) if categories else None
        results: List[SearchResult] = []
        with _connect(self.meta_db_path) as conn:
            for i in idx.tolist():
                doc_id = int(self._doc_ids[i])
                chunk_id = int(self._chunk_ids[i])
                row = conn.execute(
                    "SELECT d.doc_id,d.url,d.title,d.snippet,d.source,d.category,d.published_date,d.content,c.chunk_text FROM docs d JOIN chunks c ON c.doc_id=d.doc_id WHERE c.chunk_id=?",
                    (chunk_id,),
                ).fetchone()
                if not row:
                    continue
                cat = row["category"] or "corpus"
                if wanted_cats and cat not in wanted_cats:
                    continue
                chunk = _norm_space(row["chunk_text"] or "")
                content = _norm_space(row["content"] or "")[:1200]
                snippet = chunk[:500] or _norm_space(row["snippet"] or "")[:500]
                results.append(SearchResult(
                    title=row["title"] or "(untitled)",
                    url=row["url"] or "",
                    snippet=snippet,
                    source=row["source"] or "Ghana Offline Index",
                    category=cat,
                    content=chunk or content,
                    published_date=row["published_date"],
                    score=float(scores[i]),
                    metadata={"offline_chunk_index": True, "chunk_id": chunk_id, "doc_id": doc_id},
                ))
                if len(results) >= top_k:
                    break
        return results


def download_corpus_from_hf(dest_path: str = DEFAULT_CORPUS_PATH, repo_id: str = "ghanaopenai/ghana-search-corpus", filename: str = "ghana_search_corpus.jsonl") -> str:
    from huggingface_hub import hf_hub_download
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", local_dir=os.path.dirname(dest_path), local_dir_use_symlinks=False)
    # hf_hub_download may save with same filename in local_dir; ensure expected path
    if path != dest_path and os.path.exists(path) and not os.path.exists(dest_path):
        os.replace(path, dest_path)
    return dest_path if os.path.exists(dest_path) else path


def build_chunk_index(
    corpus_path: str = DEFAULT_CORPUS_PATH,
    out_npz: str = DEFAULT_INDEX_NPZ,
    out_meta_db: str = DEFAULT_META_DB,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 8192,
    max_chunks_per_doc: int = 8,
    include_corpus_jsonl: bool = True,
) -> Dict[str, Any]:
    from model2vec import StaticModel

    if os.path.exists(out_meta_db):
        os.remove(out_meta_db)
    init_meta_db(out_meta_db)

    t0 = time.time()
    doc_count = 0
    chunk_count = 0
    with _connect(out_meta_db) as conn:
        for rec in iter_local_records(include_corpus_jsonl=include_corpus_jsonl, corpus_path=corpus_path):
            title = rec.get("title") or ""
            snippet = _norm_space(rec.get("snippet") or "")
            content = rec.get("content") or ""
            chunks = chunk_text(title, snippet, content, max_chunks=max_chunks_per_doc)
            if not chunks:
                continue
            conn.execute(
                "INSERT INTO docs(doc_id,url,title,snippet,source,category,published_date,content) VALUES(?,?,?,?,?,?,?,?)",
                (doc_count, rec.get("url") or "", title, snippet[:500], rec.get("source") or "", rec.get("category") or "corpus", rec.get("published_date"), _norm_space(content)[:1200]),
            )
            for ch in chunks:
                conn.execute("INSERT INTO chunks(chunk_id,doc_id,chunk_text) VALUES(?,?,?)", (chunk_count, doc_count, ch))
                chunk_count += 1
            doc_count += 1
            if doc_count % 10000 == 0:
                conn.commit()
                print(f"prepared docs={doc_count} chunks={chunk_count}", flush=True)
        conn.commit()
        total_chunks = chunk_count
        print(f"Encoding {total_chunks} chunks from {doc_count} docs with {model_name}...", flush=True)

    model = StaticModel.from_pretrained(model_name)
    probe = np.asarray(model.encode(["ghana probe"]), dtype=np.float32)
    dim = int(probe.shape[1])
    emb_tmp = out_npz + ".emb.memmap"
    emb = np.lib.format.open_memmap(emb_tmp, mode="w+", dtype=np.float16, shape=(total_chunks, dim))

    done = 0
    with _connect(out_meta_db) as conn:
        cur = conn.execute("SELECT chunk_text FROM chunks ORDER BY chunk_id")
        while True:
            rows = cur.fetchmany(batch_size)
            if not rows:
                break
            buf_texts = [r["chunk_text"] for r in rows]
            e = np.asarray(model.encode(buf_texts), dtype=np.float32)
            norms = np.linalg.norm(e, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            e = (e / norms).astype(np.float16)
            emb[done:done + len(e)] = e
            done += len(e)
            if done % (batch_size * 10) == 0 or done == total_chunks:
                print(f"  encoded {done}/{total_chunks}", flush=True)
        _meta_set(conn, "model_name", model_name)
        _meta_set(conn, "doc_count", str(doc_count))
        _meta_set(conn, "chunk_count", str(total_chunks))
        _meta_set(conn, "created_at", str(time.time()))
        _meta_set(conn, "corpus_path", os.path.abspath(corpus_path) if corpus_path else "")
    emb.flush()
    del emb

    with _connect(out_meta_db) as conn:
        doc_ids = np.array([int(r["doc_id"]) for r in conn.execute("SELECT doc_id FROM chunks ORDER BY chunk_id")], dtype=np.int32)
    emb = np.load(emb_tmp, mmap_mode="r")

    os.makedirs(os.path.dirname(out_npz) or ".", exist_ok=True)
    emb_out = out_npz.replace(".npz", ".npy")
    ids_out = out_npz.replace(".npz", "_ids.npz")
    np.save(emb_out, emb)
    np.savez(ids_out, doc_ids=doc_ids, chunk_ids=np.arange(len(doc_ids), dtype=np.int32))
    # keep a tiny stub npz for backward compat/availability checks
    np.savez(out_npz, doc_ids=doc_ids, chunk_ids=np.arange(len(doc_ids), dtype=np.int32))
    try:
        os.remove(emb_tmp)
    except OSError:
        pass
    return {
        "docs": int(doc_count),
        "chunks": int(total_chunks),
        "model": model_name,
        "npz": out_npz,
        "meta_db": out_meta_db,
        "seconds": round(time.time() - t0, 2),
        "npz_mb": round(os.path.getsize(out_npz) / 1024 / 1024, 2),
        "meta_db_mb": round(os.path.getsize(out_meta_db) / 1024 / 1024, 2),
    }
