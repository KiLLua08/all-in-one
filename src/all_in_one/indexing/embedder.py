"""Embedding engine for indexing Kubernetes documentation chunks.

This module provides:

- :class:`Embedder` — a small protocol so the indexer can work with any
  embedding backend.
- :class:`SentenceTransformerEmbedder` — the production implementation backed
  by ``sentence-transformers`` and the approved ``BAAI/bge-small-en-v1.5``
  model (384 dimensions, configured via :class:`IndexConfig`).

Design notes
------------
- The model is loaded **lazily** on the first :meth:`embed` call — importing
  this module never loads model weights.
- ``sentence-transformers``/``torch`` are imported inside the default loader,
  keeping module import cheap and tests fully offline (tests inject a fake
  loader).
- Document texts are embedded **without** the BGE query instruction prefix;
  query-side instructions are a retrieval-phase concern.
- Embeddings are L2-normalized (``normalize_embeddings=True``) and returned as
  plain Python ``list[list[float]]``.
- Every output is validated: vector count, dimensionality against
  ``IndexConfig.embedding_dimensions``, and finiteness (no NaN/inf).  Any
  mismatch raises :class:`EmbeddingError` — the configured model is never
  silently swapped or accepted with wrong dimensions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol

import numpy as np

from all_in_one.indexing.config import IndexConfig


class EmbeddingError(RuntimeError):
    """Raised when embedding generation or validation fails."""


class Embedder(Protocol):
    """Interface for embedding a sequence of texts into vectors."""

    @property
    def dimensions(self) -> int:
        """Expected dimensionality of each produced vector."""
        ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed *texts* and return one float vector per input text."""
        ...


def _cuda_available() -> bool:
    """Return ``True`` when PyTorch can see a CUDA device."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _resolve_device(requested: str, cuda_check: Callable[[], bool]) -> str:
    """Resolve the configured device to a concrete ``"cpu"``/``"cuda"``."""
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not cuda_check():
            raise EmbeddingError(
                "device='cuda' was requested but CUDA is not available; "
                "set device='cpu' or device='auto' in IndexConfig"
            )
        return "cuda"
    # "auto": prefer CUDA when available, otherwise fall back to CPU.
    return "cuda" if cuda_check() else "cpu"


def _default_model_loader(model_name: str, device: str) -> Any:
    """Load a SentenceTransformer model (lazy import keeps tests offline)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


class SentenceTransformerEmbedder:
    """Embed texts with a Sentence Transformers model.

    Parameters
    ----------
    config:
        :class:`IndexConfig` supplying model name, dimensions, batch size,
        and device selection.
    model_loader:
        Optional ``(model_name, device) -> model`` callable.  Defaults to
        loading ``sentence_transformers.SentenceTransformer``; tests inject a
        fake to stay offline.
    cuda_check:
        Optional ``() -> bool`` callable used for CUDA detection.  Defaults to
        ``torch.cuda.is_available``; tests inject a stub.
    """

    def __init__(
        self,
        config: IndexConfig,
        *,
        model_loader: Callable[[str, str], Any] | None = None,
        cuda_check: Callable[[], bool] | None = None,
    ) -> None:
        self._config = config
        self._loader = model_loader or _default_model_loader
        self._cuda_check = cuda_check or _cuda_available
        self._model: Any | None = None
        self._device: str | None = None

    @property
    def dimensions(self) -> int:
        return self._config.embedding_dimensions

    @property
    def model_name(self) -> str:
        return self._config.embedding_model

    @property
    def device(self) -> str | None:
        """Resolved device, or ``None`` before the model is loaded."""
        return self._device

    def close(self) -> None:
        """Release the loaded model, if any.  Safe to call repeatedly."""
        self._model = None
        self._device = None

    def _load_model(self) -> Any:
        """Load the model once, resolving and remembering the device."""
        if self._model is not None:
            return self._model
        device = _resolve_device(self._config.device, self._cuda_check)
        try:
            self._model = self._loader(self._config.embedding_model, device)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                f"failed to load embedding model {self._config.embedding_model!r}: {exc}"
            ) from exc
        self._device = device
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed *texts* in batches and return ``list[list[float]]``.

        Raises:
            EmbeddingError: on empty/invalid input, model load failure,
                unexpected vector count or dimensionality, or non-finite
                values in the output.
        """
        if isinstance(texts, str):
            raise EmbeddingError(
                "texts must be a sequence of strings, not a single string"
            )
        texts = list(texts)
        if not texts:
            raise EmbeddingError("cannot embed an empty sequence of texts")
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise EmbeddingError(
                    f"texts[{i}] must be str, got {type(text).__name__}"
                )
            if not text.strip():
                raise EmbeddingError(f"texts[{i}] is empty or whitespace-only")

        model = self._load_model()
        batch_size = self._config.batch_size
        dims = self._config.embedding_dimensions
        n_batches = (len(texts) + batch_size - 1) // batch_size
        arrays = []
        for batch_num, start in enumerate(
            range(0, len(texts), batch_size), start=1
        ):
            batch = texts[start : start + batch_size]
            try:
                encoded = model.encode(
                    batch,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    device=self._device,
                    show_progress_bar=False,
                )
                array = np.asarray(encoded, dtype=np.float32)
            except EmbeddingError:
                raise
            except Exception as exc:
                raise EmbeddingError(
                    f"embedding batch {batch_num}/{n_batches} failed for model "
                    f"{self._config.embedding_model!r}: {exc}"
                ) from exc
            expected_batch = (len(batch), dims)
            if array.shape != expected_batch:
                raise EmbeddingError(
                    f"embedding batch {batch_num}/{n_batches} returned shape "
                    f"{array.shape}, expected {expected_batch} for model "
                    f"{self._config.embedding_model!r}"
                )
            arrays.append(array)

        try:
            vectors = np.concatenate(arrays, axis=0)
        except Exception as exc:
            raise EmbeddingError(
                f"failed to combine embedding batches for model "
                f"{self._config.embedding_model!r}: {exc}"
            ) from exc
        if not np.isfinite(vectors).all():
            raise EmbeddingError("model returned non-finite embedding values (NaN/inf)")
        return vectors.tolist()
