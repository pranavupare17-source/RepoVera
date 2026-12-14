"""Embedding providers: local (fastembed), Gemini, OpenAI, and offline MockEmbedder (Section III-E)."""

from __future__ import annotations

import hashlib
import os
import re
import sys
import types
from pathlib import Path
from typing import Callable, Optional, Protocol

import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()


class Embedder(Protocol):
    name: str
    dim: int

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise rows to unit vectors (Eq. 2)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


class MockEmbedder:
    """Deterministic offline 384-d embedder (Section III-E).

    Seeds a Gaussian vector for each token from the first 8 hex digits of its MD5 hash,
    sums the token vectors, and normalises the result.
    """

    name = "mock"
    dim = 384

    def _embed_one(self, text: str) -> np.ndarray:
        tokens = re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())
        if not tokens:
            tokens = ["__empty__"]
        acc = np.zeros(self.dim, dtype=np.float64)
        for tok in tokens:
            seed = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.RandomState(seed)
            acc += rng.standard_normal(self.dim)
        norm = float(np.linalg.norm(acc))
        if norm > 1e-12:
            acc /= norm
        return acc.astype(np.float32)

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        total = len(texts)
        for i in range(0, total, batch_size):
            batch = texts[i : i + batch_size]
            for j, txt in enumerate(batch):
                out[i + j] = self._embed_one(txt)
            if progress_cb:
                progress_cb(min(i + len(batch), total), total)
        return out

    def embed_query(self, query: str) -> np.ndarray:
        return self._embed_one(query)


def _import_text_embedding():
    """Import fastembed.TextEmbedding without loading Pillow's _imaging C extension.

    fastembed.__init__ eagerly imports ImageEmbedding -> PIL.Image -> _imaging.*.pyd,
    which Windows Smart App Control can block even though RepoVera only embeds text.
    """
    class _DummyResampling:
        NEAREST = 0
        LANCZOS = 1
        BILINEAR = 2
        BICUBIC = 3
        BOX = 4
        HAMMING = 5

    injected: list[str] = []
    if "PIL" not in sys.modules:
        pil_mod = types.ModuleType("PIL")
        pil_mod.__path__ = []  # type: ignore[attr-defined]
        img_mod = types.ModuleType("PIL.Image")
        img_mod.Image = object  # type: ignore[attr-defined]
        img_mod.Resampling = _DummyResampling  # type: ignore[attr-defined]
        img_mod.NEAREST = 0  # type: ignore[attr-defined]
        img_mod.LANCZOS = 1  # type: ignore[attr-defined]
        img_mod.BILINEAR = 2  # type: ignore[attr-defined]
        img_mod.BICUBIC = 3  # type: ignore[attr-defined]
        pil_mod.Image = img_mod  # type: ignore[attr-defined]
        sys.modules["PIL"] = pil_mod
        sys.modules["PIL.Image"] = img_mod
        injected = ["PIL", "PIL.Image"]

    try:
        from fastembed import TextEmbedding

        return TextEmbedding
    finally:
        for mod_name in injected:
            sys.modules.pop(mod_name, None)


class LocalFastEmbedder:
    """Local ONNX embeddings via fastembed (BAAI/bge-small-en-v1.5, 384-d)."""

    name = "local"
    dim = 384

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", max_chars: int = 480) -> None:
        TextEmbedding = _import_text_embedding()

        self.model_name = model_name
        self.max_chars = max_chars
        cache_dir = os.getenv("FASTEMBED_CACHE_PATH", "").strip() or None
        if cache_dir is None:
            local_model_dir = Path(__file__).resolve().parent.parent / "data" / "cache" / "fastembed"
            if local_model_dir.exists():
                cache_dir = str(local_model_dir)
        kwargs: dict = {"model_name": model_name}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
            if any(Path(cache_dir).glob("models--*")):
                kwargs["local_files_only"] = True
        self._model = TextEmbedding(**kwargs)

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 64,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        total = len(texts)
        chunks_vecs: list[np.ndarray] = []
        done = 0
        step = max(batch_size, 64)
        for i in range(0, total, step):
            batch = [t[: self.max_chars] for t in texts[i : i + step]]
            vecs = np.array(list(self._model.embed(batch, batch_size=step)), dtype=np.float32)
            chunks_vecs.append(l2_normalize(vecs))
            done = min(i + len(batch), total)
            if progress_cb:
                progress_cb(done, total)
        return np.vstack(chunks_vecs)

    def embed_query(self, query: str) -> np.ndarray:
        vec = np.array(list(self._model.embed([query]))[0], dtype=np.float32)
        return l2_normalize(vec)


class GeminiEmbedder:
    """Google Gemini embeddings (text-embedding-004, 768-d)."""

    name = "gemini"
    dim = 768

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for EMBEDDER=gemini")
        self.model = (model or os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004")).strip()

    def _embed_batch(self, batch: list[str]) -> np.ndarray:
        from google import genai

        client = genai.Client(api_key=self.api_key)
        resp = client.models.embed_content(model=self.model, contents=batch)
        vecs = [np.array(e.values, dtype=np.float32) for e in resp.embeddings]
        arr = np.vstack(vecs)
        self.dim = arr.shape[1]
        return l2_normalize(arr)

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        all_vecs: list[np.ndarray] = []
        total = len(texts)
        for i in range(0, total, batch_size):
            batch = texts[i : i + batch_size]
            all_vecs.append(self._embed_batch(batch))
            if progress_cb:
                progress_cb(min(i + len(batch), total), total)
        return np.vstack(all_vecs)

    def embed_query(self, query: str) -> np.ndarray:
        return self._embed_batch([query])[0]


class OpenAIEmbedder:
    """OpenAI text-embedding-3-small (1536-d) via REST API."""

    name = "openai"
    dim = 1536

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for EMBEDDER=openai")
        self.model = (model or os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")).strip()

    def _embed_batch(self, batch: list[str]) -> np.ndarray:
        resp = requests.post(
            "https://api.openai.com/v1/embeddings",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.model, "input": batch},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        data.sort(key=lambda item: item["index"])
        arr = np.array([item["embedding"] for item in data], dtype=np.float32)
        self.dim = arr.shape[1]
        return l2_normalize(arr)

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        all_vecs: list[np.ndarray] = []
        total = len(texts)
        for i in range(0, total, batch_size):
            batch = texts[i : i + batch_size]
            all_vecs.append(self._embed_batch(batch))
            if progress_cb:
                progress_cb(min(i + len(batch), total), total)
        return np.vstack(all_vecs)

    def embed_query(self, query: str) -> np.ndarray:
        return self._embed_batch([query])[0]


def get_embedder(kind: Optional[str] = None) -> Embedder:
    """Factory returning the configured embedder (local|gemini|openai|mock)."""
    mode = (kind or os.getenv("EMBEDDER", "local")).strip().lower()
    if mode == "mock":
        return MockEmbedder()
    if mode == "gemini":
        return GeminiEmbedder()
    if mode == "openai":
        return OpenAIEmbedder()
    if mode == "local":
        try:
            return LocalFastEmbedder()
        except Exception:
            # Graceful fallback if offline model hasn't been downloaded yet
            return MockEmbedder()
    raise ValueError(f"Unknown EMBEDDER={mode!r}; expected local, gemini, openai, or mock.")
