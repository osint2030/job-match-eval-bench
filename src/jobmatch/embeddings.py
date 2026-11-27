"""Text embedders with an on-disk cache.

An embedder maps a list of strings to an (n, dim) array of L2-normalised vectors, so cosine
similarity is a dot product. `SentenceTransformerEmbedder` wraps a sentence-transformers model;
tests use tiny fake embedders that implement the same protocol.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


def _extended_attention_mask(self, attention_mask, input_shape=None, device=None, dtype=None):
    """The encoder branch of the helper transformers 4.x had on every model (removed in 5.x)."""
    import torch

    dtype = dtype or next(self.parameters()).dtype
    if attention_mask.dim() == 3:
        ext = attention_mask[:, None, :, :]
    elif attention_mask.dim() == 2:
        ext = attention_mask[:, None, None, :]
    else:
        raise ValueError(f"wrong shape for attention_mask: {tuple(attention_mask.shape)}")
    ext = ext.to(dtype=dtype)
    return (1.0 - ext) * torch.finfo(dtype).min


def _restore_extended_attention_mask(model) -> None:
    """Remote model code written for transformers 4.x (e.g. nomic-bert) still calls
    `get_extended_attention_mask`, which transformers 5 removed. Put it back where it is missing."""
    for module in model.modules():
        cls = type(module)
        if cls.__module__.startswith("transformers_modules") and not hasattr(
            cls, "get_extended_attention_mask"
        ):
            cls.get_extended_attention_mask = _extended_attention_mask


class SentenceTransformerEmbedder:
    """sentence-transformers model, optionally truncated to `dim` (Matryoshka-style).

    Truncation keeps the first `dim` coordinates and re-normalises. It is only meaningful for
    models trained for it (e.g. nomic-embed-text-v1.5); for other models leave `dim` unset.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dim: int | None = None,
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
        doc_prefix: str = "",
        cache_dir: Path | str | None = Path("cache/embeddings"),
        trust_remote_code: bool = False,
        batch_size: int = 32,
    ):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self._model = SentenceTransformer(model_name, trust_remote_code=trust_remote_code)
        if trust_remote_code:
            _restore_extended_attention_mask(self._model)
        # The method was renamed in newer sentence-transformers releases; support both.
        new_name = getattr(self._model, "get_embedding_dimension", None)
        native = new_name() if new_name else self._model.get_sentence_embedding_dimension()
        if dim is not None and dim > native:
            raise ValueError(f"dim {dim} exceeds the model's native dimension {native}")
        self.dim = dim or native
        self.name = model_name if self.dim == native else f"{model_name}@{self.dim}"
        self._query_prefix, self._doc_prefix = query_prefix, doc_prefix
        self._batch_size = batch_size
        self._cache = Path(cache_dir) / re.sub(r"[^\w.-]+", "_", self.name) if cache_dir else None

    # ------------------------------------------------------------------ public
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([self._doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self._query_prefix + text])[0]

    # ----------------------------------------------------------------- internals
    def _path(self, text: str) -> Path | None:
        if self._cache is None:
            return None
        return self._cache / f"{hashlib.sha1(text.encode()).hexdigest()}.npy"

    def _embed(self, texts: list[str]) -> np.ndarray:
        out: list[np.ndarray | None] = [None] * len(texts)
        missing: list[int] = []
        for i, t in enumerate(texts):
            p = self._path(t)
            if p is not None and p.exists():
                out[i] = np.load(p)
            else:
                missing.append(i)

        if missing:
            vecs = self._model.encode(
                [texts[i] for i in missing], batch_size=self._batch_size,
                normalize_embeddings=True, show_progress_bar=False,
            )
            vecs = _normalize(np.asarray(vecs, dtype=np.float32)[:, : self.dim])
            for i, v in zip(missing, vecs, strict=True):
                out[i] = v
                p = self._path(texts[i])
                if p is not None:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    np.save(p, v)
        return np.stack(out)  # type: ignore[arg-type]


class TruncatedEmbedder:
    """Matryoshka-style view of another embedder: keep the first `dim` coordinates, re-normalise.

    The wrapped embedder runs once per text (and caches it); every truncated view reuses those
    vectors, so sweeping several dimensions costs one model pass, not one per dimension.
    Only meaningful for models trained for truncation (e.g. nomic-embed-text-v1.5).
    """

    def __init__(self, base: Embedder, dim: int):
        if not 0 < dim <= base.dim:
            raise ValueError(f"dim must be in 1..{base.dim}, got {dim}")
        self.base, self.dim = base, dim
        self.name = base.name if dim == base.dim else f"{base.name}@{dim}"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.asarray(self.base.embed_documents(texts))[:, : self.dim])

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(np.asarray(self.base.embed_query(text))[None, : self.dim])[0]
