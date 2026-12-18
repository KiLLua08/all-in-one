"""Configuration for the embedding and indexing pipeline.

:class:`IndexConfig` is a plain dataclass with sensible defaults matching the
approved Task 5 design (``BAAI/bge-small-en-v1.5``, 384 dimensions, cosine
distance, embedded local Qdrant).  Values can be overridden through environment
variables prefixed with ``INDEX_`` — for example ``INDEX_BATCH_SIZE=32`` — via
:meth:`IndexConfig.from_env`.

The configuration is deliberately explicit: the embedding model name and the
vector dimensions are recorded alongside the index so that an incompatible
model or dimension count can never silently reuse an existing collection.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Distance metrics supported by Qdrant vector configurations.
_ALLOWED_DISTANCES = frozenset({"Cosine", "Euclid", "Dot", "Manhattan"})
# Device selection for embedding: auto-detect CUDA, or force one backend.
_ALLOWED_DEVICES = frozenset({"auto", "cpu", "cuda"})

_ENV_PREFIX = "INDEX_"


@dataclass(frozen=True)
class IndexConfig:
    """Immutable configuration for embedding generation and indexing."""

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimensions: int = 384
    distance: str = "Cosine"
    collection_name: str = "k8s_docs"
    qdrant_path: Path = Path("data") / "index" / "qdrant"
    batch_size: int = 64
    device: str = "auto"

    def __post_init__(self) -> None:
        """Validate configuration values, raising ``ValueError`` on bad input."""
        if not self.embedding_model.strip():
            raise ValueError("embedding_model must be a non-empty string")
        for name in ("embedding_dimensions", "batch_size"):
            value = getattr(self, name)
            # bool is a subclass of int; reject it explicitly.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
        if self.embedding_dimensions <= 0:
            raise ValueError(
                f"embedding_dimensions must be positive, got {self.embedding_dimensions}"
            )
        if self.distance not in _ALLOWED_DISTANCES:
            raise ValueError(
                f"distance must be one of {sorted(_ALLOWED_DISTANCES)}, got {self.distance!r}"
            )
        if not self.collection_name.strip():
            raise ValueError("collection_name must be a non-empty string")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.device not in _ALLOWED_DEVICES:
            raise ValueError(
                f"device must be one of {sorted(_ALLOWED_DEVICES)}, got {self.device!r}"
            )

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> IndexConfig:
        """Build a config from environment variables (``INDEX_*`` prefix).

        Only variables that are set override the defaults; ``env`` defaults to
        :data:`os.environ` and may be supplied in tests.
        """
        source = os.environ if env is None else env

        def _get(name: str) -> str | None:
            return source.get(f"{_ENV_PREFIX}{name}")

        kwargs: dict[str, object] = {}
        if (model := _get("EMBEDDING_MODEL")) is not None:
            kwargs["embedding_model"] = model
        if (dims := _get("EMBEDDING_DIMENSIONS")) is not None:
            kwargs["embedding_dimensions"] = int(dims)
        if (distance := _get("DISTANCE")) is not None:
            kwargs["distance"] = distance
        if (collection := _get("COLLECTION_NAME")) is not None:
            kwargs["collection_name"] = collection
        if (qdrant_path := _get("QDRANT_PATH")) is not None:
            kwargs["qdrant_path"] = Path(qdrant_path)
        if (batch_size := _get("BATCH_SIZE")) is not None:
            kwargs["batch_size"] = int(batch_size)
        if (device := _get("DEVICE")) is not None:
            kwargs["device"] = device
        return cls(**kwargs)  # type: ignore[arg-type]
