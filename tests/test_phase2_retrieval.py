"""Phase 2 tests: embedder, FAISS dense search + symbol boost, BM25, RRF fusion."""

from pathlib import Path
import numpy as np
import pytest

from repovera.ingest import ingest_repository
from repovera.chunker import chunk_repository
from repovera.embedder import MockEmbedder, get_embedder
from repovera.dense import DenseIndex, SYMBOL_BOOST_LAMBDA
from repovera.bm25 import BM25Index, code_tokenize
from repovera.fusion import fuse_ranks, hybrid_search


SAMPLE_REPO = Path(__file__).parent / "sample_repo"


def _load_sample_chunks():
    res = ingest_repository(str(SAMPLE_REPO))
    return chunk_repository(res.scan_dir, res.files)


def test_mock_embedder_deterministic_and_normalized():
    emb = MockEmbedder()
    v1 = emb.embed_query("TokenService verify_token")
    v2 = emb.embed_query("TokenService verify_token")
    assert v1.shape == (384,)
    assert np.allclose(v1, v2)
    assert np.isclose(np.linalg.norm(v1), 1.0, atol=1e-5)

    batch_progress = []
    mat = emb.embed_texts(["alpha", "beta", "gamma"], batch_size=2, progress_cb=lambda d, t: batch_progress.append((d, t)))
    assert mat.shape == (3, 384)
    assert batch_progress == [(2, 3), (3, 3)]
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_bm25_code_tokenizer():
    toks = code_tokenize("verify_token DatabasePool HTTPServer")
    assert "verify_token" in toks
    assert "verify" in toks
    assert "token" in toks
    assert "databasepool" in toks
    assert "database" in toks
    assert "pool" in toks
    assert "httpserver" in toks
    assert "http" in toks
    assert "server" in toks


def test_dense_search_and_symbol_boost(tmp_path: Path):
    chunks = _load_sample_chunks()
    emb = MockEmbedder()
    dense = DenseIndex.build(chunks, emb, batch_size=8)

    hits = dense.search("TokenService revoked_tokens", emb, k=5)
    assert len(hits) == 5
    # TokenService chunks should receive symbol boost
    boosted_names = [h.chunk.name for h in hits if h.boosted]
    assert "TokenService" in boosted_names or any(h.chunk.parent == "TokenService" for h in hits if h.boosted)
    for h in hits:
        if h.boosted:
            assert np.isclose(h.score, h.cosine_score + SYMBOL_BOOST_LAMBDA, atol=1e-5)

    # Persistence round-trip
    dense.save(tmp_path)
    loaded = DenseIndex.load(tmp_path, chunks)
    hits2 = loaded.search("TokenService revoked_tokens", emb, k=5)
    assert [h.chunk.id for h in hits] == [h.chunk.id for h in hits2]


def test_bm25_exact_symbol_lookup():
    chunks = _load_sample_chunks()
    bm25 = BM25Index(chunks)
    hits = bm25.search("TokenService.revoked_tokens", k=3)
    assert hits
    assert hits[0].chunk.file == "auth.py"
    assert "revoked_tokens" in hits[0].chunk.source


def test_rrf_fusion_ranks_and_tiebreak():
    chunks = _load_sample_chunks()
    emb = MockEmbedder()
    dense = DenseIndex.build(chunks, emb)
    bm25 = BM25Index(chunks)

    indegrees = {
        "DatabasePool.acquire": 3,
        "execute_query_with_retry": 2,
        "TokenService.verify_token": 1,
    }
    fused = hybrid_search(
        "How is token expiration verified in the database pool?",
        dense,
        bm25,
        emb,
        graph_indegrees=indegrees,
        k=6,
    )
    assert len(fused) == 6
    assert [h.rank for h in fused] == [1, 2, 3, 4, 5, 6]
    assert all(h.rrf_score > 0 for h in fused)
    assert any(h.dense_rank is not None and h.bm25_rank is not None for h in fused)
    assert any(h.graph_rank is not None for h in fused)


def test_local_fastembed_if_cached():
    emb = get_embedder("local")
    v = emb.embed_query("verify token signature")
    assert v.shape == (384,)
    assert np.isclose(np.linalg.norm(v), 1.0, atol=1e-4)


def test_local_fastembed_skips_pil_imaging():
    import sys
    from repovera.embedder import _import_text_embedding

    for mod in [k for k in list(sys.modules) if k == "PIL" or k.startswith("PIL.")]:
        sys.modules.pop(mod, None)
    cls = _import_text_embedding()
    assert cls.__name__ == "TextEmbedding"
    assert "PIL._imaging" not in sys.modules
    assert "PIL" not in sys.modules
