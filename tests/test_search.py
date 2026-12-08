import os
import numpy as np

from ghana_mcp.chunk_index import ChunkIndex
from ghana_mcp.providers.base import SearchResult
from ghana_mcp.server import (
    _execute_search,
    category_counts,
    normalize_categories,
    normalize_search_payload,
)


class FakeIndex:
    available = True

    def search(self, query, top_k=50, categories=None, candidate_pool=400):
        return [
            SearchResult(
                title="Korle Bu Teaching Hospital",
                url="https://example.com/korle-bu",
                snippet="Major hospital in Accra, Ghana.",
                source="Ghana Offline Index",
                category="wikipedia",
                content="Korle Bu Teaching Hospital is a major hospital in Accra.",
                score=0.9,
                metadata={"offline_chunk_index": True, "chunk_id": 1, "doc_id": 1},
            ),
            SearchResult(
                title="KNUST admission requirements",
                url="https://example.com/knust",
                snippet="KNUST admission requirements and application process.",
                source="Ghana Offline Index",
                category="academic",
                content="Applicants must meet the published KNUST admission requirements.",
                score=0.8,
                metadata={"offline_chunk_index": True, "chunk_id": 2, "doc_id": 2},
            ),
        ][:top_k]


def test_offline_index_search_returns_chunks(tmp_path):
    meta = tmp_path / "meta.db"
    npy = tmp_path / "chunk_index.npy"
    ids = tmp_path / "chunk_index_ids.npz"
    npz = tmp_path / "chunk_index.npz"

    # minimal meta db
    import sqlite3
    conn = sqlite3.connect(meta)
    conn.execute("CREATE TABLE docs(doc_id INTEGER PRIMARY KEY,url TEXT,title TEXT,snippet TEXT,source TEXT,category TEXT,published_date TEXT,content TEXT)")
    conn.execute("CREATE TABLE chunks(chunk_id INTEGER PRIMARY KEY,doc_id INTEGER,chunk_text TEXT)")
    conn.execute("INSERT INTO docs VALUES(1,'https://example.com/a','Ghana Cocoa','cocoa snippet','Source','news',NULL,'')")
    conn.execute("INSERT INTO chunks VALUES(1,1,'Ghana cocoa export sector overview and policy context.')")
    conn.commit(); conn.close()

    emb = np.array([[1.0] + [0.0]*511], dtype=np.float16)
    np.save(npy, emb)
    np.savez(ids, doc_ids=np.array([1], dtype=np.int32), chunk_ids=np.array([1], dtype=np.int32))
    np.savez(npz, doc_ids=np.array([1], dtype=np.int32), chunk_ids=np.array([1], dtype=np.int32))

    idx = ChunkIndex(npz_path=str(npz), meta_db_path=str(meta))
    idx.encode_query = lambda q: np.array([1.0] + [0.0]*511, dtype=np.float32)
    res = idx.search("cocoa", top_k=5)
    assert len(res) == 1
    assert res[0].metadata["chunk_id"] == 1
    assert "cocoa" in res[0].content.lower()


def test_execute_search_offline_uses_chunk_index(monkeypatch):
    from ghana_mcp import server
    monkeypatch.setattr(server, "chunk_index", FakeIndex())
    # disable local entity/location side effects
    server.entity_matcher._loaded = False
    monkeypatch.setattr(server.entity_provider, "search", lambda *a, **k: [])
    monkeypatch.setattr(server.articles_provider, "search", lambda *a, **k: [])
    monkeypatch.setattr(server.location_finder, "lookup_location", lambda *a, **k: {"found": False})

    results = _execute_search("hospital in accra", top_k=10)
    assert results
    assert any(r.url == "https://example.com/korle-bu" for r in results)
    assert any((r.metadata or {}).get("offline_chunk_index") for r in results)


def test_execute_search_returns_top_chunks_not_one_per_doc(monkeypatch):
    from ghana_mcp import server

    class SameDocIndex:
        available = True
        def search(self, query, top_k=50, categories=None, candidate_pool=400):
            return [
                SearchResult(title="Doc A chunk 1", url="https://example.com/a", snippet="c1", source="s", category="news", content="c1", score=0.9, metadata={"offline_chunk_index": True, "chunk_id": 10, "doc_id": 7}),
                SearchResult(title="Doc A chunk 2", url="https://example.com/a", snippet="c2", source="s", category="news", content="c2", score=0.8, metadata={"offline_chunk_index": True, "chunk_id": 11, "doc_id": 7}),
            ][:top_k]

    monkeypatch.setattr(server, "chunk_index", SameDocIndex())
    server.entity_matcher._loaded = False
    monkeypatch.setattr(server.entity_provider, "search", lambda *a, **k: [])
    monkeypatch.setattr(server.articles_provider, "search", lambda *a, **k: [])
    monkeypatch.setattr(server.location_finder, "lookup_location", lambda *a, **k: {"found": False})

    results = _execute_search("test", top_k=50)
    assert [r.metadata["chunk_id"] for r in results if r.metadata.get("chunk_id")] == [10, 11]


def test_normalize_search_payload_dedupes_and_sorts_categories():
    payload = normalize_search_payload(
        {
            "results": [
                {"url": "https://example.com/a", "title": "A", "score": 10, "source": "s", "category": "news"},
                {"url": "https://example.com/a", "title": "A duplicate", "score": 20, "source": "s", "category": "news"},
                {"url": "https://example.com/b", "title": "B", "score": 5, "source": "s", "category": "wikipedia"},
            ],
            "categories": ["news", "wikipedia"],
        }
    )

    assert [r["url"] for r in payload["results"]] == ["https://example.com/a", "https://example.com/b"]
    assert payload["results"][0]["title"] == "A duplicate"
    assert payload["total"] == 2
    assert payload["category_counts"] == {"news": 1, "wikipedia": 1}


def test_category_helpers_normalize_values():
    cats = normalize_categories(["News", "wikipedia", "news", "", "  "])
    assert cats == ["news", "wikipedia"]
    assert category_counts([{"category": "news"}, {"category": "news"}, {"category": "academic"}]) == {
        "news": 2,
        "academic": 1,
    }
