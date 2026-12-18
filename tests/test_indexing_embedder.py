"""Offline tests for the embedding engine.

All tests inject a fake model loader — no real SentenceTransformer weights are
downloaded or loaded.  A real-model smoke test is available only when
``RUN_MODEL_TESTS=1`` is set in the environment.
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import pytest

from all_in_one.indexing.config import IndexConfig
from all_in_one.indexing.embedder import (
    EmbeddingError,
    SentenceTransformerEmbedder,
    _resolve_device,
)


class FakeModel:
    """Stand-in for ``sentence_transformers.SentenceTransformer``."""

    def __init__(self, dim: int = 384, fill: float = 0.1) -> None:
        self.dim = dim
        self.fill = fill
        self.encode_calls: list[dict[str, Any]] = []

    def encode(self, sentences, **kwargs):
        self.encode_calls.append({"sentences": list(sentences), **kwargs})
        n = len(sentences)
        # Deterministic, finite, non-normalized vectors of the configured dim.
        return np.full((n, self.dim), self.fill, dtype=np.float32)


class FakeLoader:
    """Callable ``(model_name, device) -> FakeModel`` that records calls."""

    def __init__(self, model: FakeModel | None = None, error: Exception | None = None):
        self.model = model if model is not None else FakeModel()
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def __call__(self, model_name: str, device: str):
        self.calls.append((model_name, device))
        if self.error is not None:
            raise self.error
        return self.model


def _embedder(
    *,
    config: IndexConfig | None = None,
    loader: FakeLoader | None = None,
    cuda: bool = False,
) -> tuple[SentenceTransformerEmbedder, FakeLoader]:
    loader = loader or FakeLoader()
    emb = SentenceTransformerEmbedder(
        config or IndexConfig(), model_loader=loader, cuda_check=lambda: cuda
    )
    return emb, loader


class TestLazyLoading:
    def test_model_not_loaded_until_embed(self):
        _, loader = _embedder()
        emb = SentenceTransformerEmbedder(
            IndexConfig(), model_loader=loader, cuda_check=lambda: False
        )
        assert loader.calls == []
        assert emb.device is None
        emb.embed(["hello"])
        assert len(loader.calls) == 1
        assert emb.device == "cpu"

    def test_model_loaded_only_once(self):
        emb, loader = _embedder()
        emb.embed(["a"])
        emb.embed(["b", "c"])
        assert len(loader.calls) == 1

    def test_configured_model_name_passed_to_loader(self):
        cfg = IndexConfig(embedding_model="custom/model-name")
        _, loader = _embedder(config=cfg)
        _.embed(["text"])
        assert loader.calls[0][0] == "custom/model-name"


class TestDeviceSelection:
    def test_cpu_device(self):
        emb, loader = _embedder(config=IndexConfig(device="cpu"), cuda=True)
        emb.embed(["x"])
        assert loader.calls[0][1] == "cpu"
        assert emb.device == "cpu"

    def test_auto_uses_cuda_when_available(self):
        emb, loader = _embedder(config=IndexConfig(device="auto"), cuda=True)
        emb.embed(["x"])
        assert loader.calls[0][1] == "cuda"

    def test_auto_falls_back_to_cpu(self):
        emb, loader = _embedder(config=IndexConfig(device="auto"), cuda=False)
        emb.embed(["x"])
        assert loader.calls[0][1] == "cpu"

    def test_explicit_cuda_fails_when_unavailable(self):
        emb, loader = _embedder(config=IndexConfig(device="cuda"), cuda=False)
        with pytest.raises(EmbeddingError, match="CUDA is not available"):
            emb.embed(["x"])
        assert loader.calls == []  # model never loaded

    def test_explicit_cuda_succeeds_when_available(self):
        emb, loader = _embedder(config=IndexConfig(device="cuda"), cuda=True)
        emb.embed(["x"])
        assert loader.calls[0][1] == "cuda"

    def test_resolve_device_directly(self):
        assert _resolve_device("cpu", lambda: True) == "cpu"
        assert _resolve_device("auto", lambda: True) == "cuda"
        assert _resolve_device("auto", lambda: False) == "cpu"
        with pytest.raises(EmbeddingError):
            _resolve_device("cuda", lambda: False)


class TestBatching:
    def test_encode_called_with_configured_batch_size(self):
        emb, _ = _embedder(config=IndexConfig(batch_size=8))
        emb.embed(["t"] * 3)
        model = emb._model
        assert model.encode_calls[0]["batch_size"] == 8

    def test_multiple_batches_for_large_input(self):
        model = FakeModel()
        loader = FakeLoader(model)
        emb, _ = _embedder(
            config=IndexConfig(batch_size=4), loader=loader
        )
        texts = [f"doc {i}" for i in range(10)]
        vectors = emb.embed(texts)
        assert len(model.encode_calls) == 3  # 4 + 4 + 2
        assert [len(c["sentences"]) for c in model.encode_calls] == [4, 4, 2]
        assert len(vectors) == 10
        assert all(len(v) == 384 for v in vectors)

    def test_normalization_flag_requested(self):
        emb, _ = _embedder()
        emb.embed(["t"])
        model = emb._model
        call = model.encode_calls[0]
        assert call["normalize_embeddings"] is True
        assert call["convert_to_numpy"] is True
        assert call["show_progress_bar"] is False


class TestOutputValidation:
    def test_output_is_plain_python_floats(self):
        emb, _ = _embedder()
        vectors = emb.embed(["a", "b"])
        assert isinstance(vectors, list)
        assert all(isinstance(v, list) for v in vectors)
        assert all(isinstance(x, float) for v in vectors for x in v)

    def test_wrong_dimensions_rejected(self):
        loader = FakeLoader(FakeModel(dim=512))
        emb, _ = _embedder(loader=loader)
        with pytest.raises(EmbeddingError, match="shape"):
            emb.embed(["x"])

    def test_non_finite_values_rejected(self):
        model = FakeModel()
        original_encode = model.encode

        def bad_encode(sentences, **kwargs):
            arr = original_encode(sentences, **kwargs)
            arr[0, 0] = float("nan")
            return arr

        model.encode = bad_encode  # type: ignore[method-assign]
        emb, _ = _embedder(loader=FakeLoader(model))
        with pytest.raises(EmbeddingError, match="non-finite"):
            emb.embed(["x", "y"])

    def test_wrong_vector_count_rejected(self):
        model = FakeModel()

        def short_encode(sentences, **kwargs):
            return np.zeros((len(sentences) - 1, model.dim), dtype=np.float32)

        model.encode = short_encode  # type: ignore[method-assign]
        emb, _ = _embedder(loader=FakeLoader(model))
        with pytest.raises(EmbeddingError, match="shape"):
            emb.embed(["x", "y"])


class TestInputValidation:
    @pytest.mark.parametrize("texts", [[], (), ["   "], ["ok", ""], ["ok", None], ["ok", 42]])
    def test_invalid_inputs_rejected(self, texts):
        emb, loader = _embedder()
        with pytest.raises(EmbeddingError):
            emb.embed(texts)
        assert loader.calls == []  # fails before loading the model

    def test_bare_string_rejected(self):
        emb, _ = _embedder()
        with pytest.raises(EmbeddingError, match="sequence of strings"):
            emb.embed("just a string")  # type: ignore[arg-type]

    def test_empty_sequence_rejected(self):
        emb, _ = _embedder()
        with pytest.raises(EmbeddingError, match="empty sequence"):
            emb.embed([])


class TestEncodeErrorHandling:
    """Errors raised inside ``model.encode()`` are normalized per batch."""

    def _emb_with_model(self, model: FakeModel, **config_kwargs) -> SentenceTransformerEmbedder:
        return SentenceTransformerEmbedder(
            IndexConfig(**config_kwargs),
            model_loader=FakeLoader(model),
            cuda_check=lambda: False,
        )

    def test_encode_exception_wrapped_with_batch_and_model(self):
        model = FakeModel()

        def boom(sentences, **kwargs):
            raise RuntimeError("CUDA out of memory")

        model.encode = boom  # type: ignore[method-assign]
        emb = self._emb_with_model(model)
        with pytest.raises(
            EmbeddingError,
            match=r"batch 1/1.*BAAI/bge-small-en-v1\.5.*CUDA out of memory",
        ):
            emb.embed(["x"])

    def test_existing_embedding_error_propagates_unchanged(self):
        model = FakeModel()

        def fail(sentences, **kwargs):
            raise EmbeddingError("custom embedder failure")

        model.encode = fail  # type: ignore[method-assign]
        emb = self._emb_with_model(model)
        with pytest.raises(EmbeddingError, match="^custom embedder failure$"):
            emb.embed(["x"])

    def test_incorrectly_shaped_batch_rejected(self):
        model = FakeModel(dim=512)  # config expects 384
        emb = self._emb_with_model(model)
        with pytest.raises(EmbeddingError, match=r"batch 1/1.*shape"):
            emb.embed(["x"])

    def test_later_batch_failure_reports_correct_batch_number(self):
        model = FakeModel()
        calls = {"n": 0}
        original_encode = model.encode

        def fail_second(sentences, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("boom on second batch")
            return original_encode(sentences, **kwargs)

        model.encode = fail_second  # type: ignore[method-assign]
        emb = self._emb_with_model(model, batch_size=2)
        with pytest.raises(EmbeddingError, match=r"batch 2/2.*boom on second batch"):
            emb.embed(["a", "b", "c", "d"])

    def test_conversion_error_wrapped(self):
        model = FakeModel()

        def ragged(sentences, **kwargs):
            # Ragged sequences cannot be converted to a single ndarray.
            return [[0.1] * 384 for _ in sentences[:-1]] + [[0.1, 0.2]]

        model.encode = ragged  # type: ignore[method-assign]
        emb = self._emb_with_model(model)
        with pytest.raises(EmbeddingError, match=r"batch 1/1"):
            emb.embed(["x", "y"])


class TestModelLoadingErrors:
    def test_loader_failure_wrapped(self):
        loader = FakeLoader(error=RuntimeError("weights corrupt"))
        emb, _ = _embedder(loader=loader)
        with pytest.raises(EmbeddingError, match="failed to load embedding model"):
            emb.embed(["x"])

    def test_embedding_error_propagates_unchanged(self):
        loader = FakeLoader(error=EmbeddingError("cuda missing"))
        emb, _ = _embedder(config=IndexConfig(device="cuda"), loader=loader, cuda=True)
        # loader itself raising EmbeddingError passes through unwrapped
        with pytest.raises(EmbeddingError, match="cuda missing"):
            emb.embed(["x"])


class TestDimensionsProperty:
    def test_dimensions_matches_config(self):
        emb, _ = _embedder(config=IndexConfig(embedding_dimensions=384))
        assert emb.dimensions == 384
        assert emb.model_name == "BAAI/bge-small-en-v1.5"


@pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1",
    reason="real-model smoke test requires RUN_MODEL_TESTS=1 and a cached model",
)
class TestRealModelSmoke:
    """Optional integration test — runs only with RUN_MODEL_TESTS=1.

    Uses the locally cached ``BAAI/bge-small-en-v1.5`` weights; may still hit
    the network on first download if the cache is absent.
    """

    def test_real_model_produces_normalized_384d_vectors(self):
        emb = SentenceTransformerEmbedder(IndexConfig(device="cpu"))
        vectors = emb.embed(["Kubernetes pods run containers.", "Deployments manage replicas."])
        assert len(vectors) == 2
        for v in vectors:
            assert len(v) == 384
            assert all(math.isfinite(x) for x in v)
            norm = math.sqrt(sum(x * x for x in v))
            assert norm == pytest.approx(1.0, abs=1e-4)
