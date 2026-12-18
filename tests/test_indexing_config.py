"""Tests for indexing configuration (``all_in_one.indexing.config``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from all_in_one.indexing.config import IndexConfig


class TestDefaults:
    def test_default_values(self):
        cfg = IndexConfig()
        assert cfg.embedding_model == "BAAI/bge-small-en-v1.5"
        assert cfg.embedding_dimensions == 384
        assert cfg.distance == "Cosine"
        assert cfg.collection_name == "k8s_docs"
        assert cfg.qdrant_path == Path("data") / "index" / "qdrant"
        assert cfg.batch_size == 64
        assert cfg.device == "auto"

    def test_config_is_immutable(self):
        cfg = IndexConfig()
        with pytest.raises(AttributeError):
            cfg.batch_size = 32  # type: ignore[misc]


class TestValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"embedding_model": ""},
            {"embedding_model": "   "},
            {"embedding_dimensions": 0},
            {"embedding_dimensions": -1},
            {"distance": "hamming"},
            {"collection_name": ""},
            {"batch_size": 0},
            {"batch_size": -5},
            {"device": "tpu"},
            {"device": "CUDA"},  # case-sensitive
        ],
    )
    def test_invalid_values_rejected(self, kwargs):
        with pytest.raises(ValueError):
            IndexConfig(**kwargs)

    @pytest.mark.parametrize(
        "field,bad_value",
        [
            ("embedding_dimensions", True),
            ("embedding_dimensions", False),
            ("embedding_dimensions", 384.0),
            ("embedding_dimensions", "384"),
            ("batch_size", True),
            ("batch_size", False),
            ("batch_size", 64.0),
        ],
    )
    def test_non_integer_values_rejected(self, field, bad_value):
        """Booleans and other non-int types are rejected for int fields."""
        with pytest.raises(TypeError):
            IndexConfig(**{field: bad_value})

    @pytest.mark.parametrize("distance", ["Cosine", "Euclid", "Dot", "Manhattan"])
    def test_allowed_distances_accepted(self, distance):
        assert IndexConfig(distance=distance).distance == distance

    @pytest.mark.parametrize("device", ["auto", "cpu", "cuda"])
    def test_allowed_devices_accepted(self, device):
        assert IndexConfig(device=device).device == device


class TestFromEnv:
    def test_defaults_when_env_empty(self):
        cfg = IndexConfig.from_env(env={})
        assert cfg == IndexConfig()

    def test_env_overrides(self):
        cfg = IndexConfig.from_env(
            env={
                "INDEX_EMBEDDING_MODEL": "sentence-transformers/all-MiniLM-L6-v2",
                "INDEX_EMBEDDING_DIMENSIONS": "384",
                "INDEX_DISTANCE": "Dot",
                "INDEX_COLLECTION_NAME": "custom",
                "INDEX_QDRANT_PATH": "data/index/test-qdrant",
                "INDEX_BATCH_SIZE": "32",
                "INDEX_DEVICE": "cpu",
            }
        )
        assert cfg.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
        assert cfg.embedding_dimensions == 384
        assert cfg.distance == "Dot"
        assert cfg.collection_name == "custom"
        assert cfg.qdrant_path == Path("data/index/test-qdrant")
        assert cfg.batch_size == 32
        assert cfg.device == "cpu"

    def test_unrelated_env_vars_ignored(self):
        cfg = IndexConfig.from_env(env={"OTHER_VAR": "x", "QDRANT_HOST": "localhost"})
        assert cfg == IndexConfig()

    def test_partial_env_override(self):
        cfg = IndexConfig.from_env(env={"INDEX_BATCH_SIZE": "16"})
        assert cfg.batch_size == 16
        assert cfg.embedding_model == "BAAI/bge-small-en-v1.5"
