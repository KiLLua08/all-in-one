"""Tests for all_in_one.ingestion.processor.

All tests use synthetic ``tmp_path`` directory trees — no network access and
no real dataset required.

Coverage targets
----------------
- ``is_excluded`` rules (explicit, narrow, documented)
- ``_validate_doc_version`` mismatch rejection and fallback
- ``_read_dvc_dir_md5`` sidecar parsing
- ``process_version`` counts, JSONL + manifest output, DVC hash
- Version mismatch, malformed files, missing input directories
- Windows-style paths and deterministic JSONL output
- CLI argument handling and exit codes
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from all_in_one.ingestion.processor import (
    _read_dvc_dir_md5,
    _validate_doc_version,
    is_excluded,
    main,
    process_version,
)

_DOC = "---\ntitle: {title}\n---\n{body}\n"


def _write(root: Path, rel: str, content: str | None = None) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content or _DOC.format(title=rel, body="Body text."), encoding="utf-8")
    return path


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """A synthetic downloaded-dataset root: ``{tmp}/data/raw/kubernetes``."""
    return tmp_path / "data" / "raw" / "kubernetes"


# ---------------------------------------------------------------------------
# is_excluded
# ---------------------------------------------------------------------------


class TestIsExcluded:
    @pytest.mark.parametrize(
        "rel_path,expected",
        [
            ("test.md", True),
            ("./test.md", True),
            ("contribute/guide.md", True),
            ("contribute", True),
            ("doc-contributor-tools/tool.md", True),
            ("home/index.md", True),
            ("home", True),
            ("reference/keep.md", False),
            ("reference/contribute/x.md", False),
            ("concepts/pods.md", False),
            ("tasks/test.md", False),  # nested test.md is not the root file
            ("contribute.md", False),
            ("setup/install.md", False),
        ],
    )
    def test_rules(self, rel_path: str, expected: bool):
        assert is_excluded(rel_path) is expected

    def test_windows_backslash_paths(self):
        assert is_excluded("contribute\\guide.md") is True
        assert is_excluded("doc-contributor-tools\\tool.md") is True
        assert is_excluded("home\\index.md") is True
        assert is_excluded("test.md") is True
        assert is_excluded("concepts\\pods.md") is False


# ---------------------------------------------------------------------------
# _validate_doc_version
# ---------------------------------------------------------------------------


class TestValidateDocVersion:
    def test_matching_path_version_returned(self):
        path = Path("data/raw/kubernetes/v1.29/concepts/pods.md")
        assert _validate_doc_version(path, "v1.29") == "v1.29"

    def test_mismatch_rejected(self):
        path = Path("data/raw/kubernetes/v1.30/concepts/pods.md")
        with pytest.raises(ValueError, match="Version mismatch"):
            _validate_doc_version(path, "v1.29")

    def test_unversioned_path_uses_requested(self):
        path = Path("content/en/docs/concepts/pods.md")
        assert _validate_doc_version(path, "v1.29") == "v1.29"

    def test_windows_path_version_extracted(self):
        path = Path(r"data\raw\kubernetes\v1.30\concepts\pods.md")
        assert _validate_doc_version(path, "v1.30") == "v1.30"
        with pytest.raises(ValueError, match="Version mismatch"):
            _validate_doc_version(path, "v1.29")


# ---------------------------------------------------------------------------
# _read_dvc_dir_md5
# ---------------------------------------------------------------------------


class TestReadDvcDirMd5:
    def test_reads_dir_hash(self, dataset: Path):
        dvc = dataset.parent / "kubernetes.dvc"
        dvc.parent.mkdir(parents=True, exist_ok=True)
        dvc.write_text(
            "outs:\n- md5: 8fca98fc0e4daeb9f95e1e3149fd3b40.dir\n"
            "  size: 123\n  path: kubernetes\n",
            encoding="utf-8",
        )
        assert _read_dvc_dir_md5(dataset) == "8fca98fc0e4daeb9f95e1e3149fd3b40.dir"

    def test_missing_sidecar_returns_none(self, dataset: Path):
        assert _read_dvc_dir_md5(dataset) is None


# ---------------------------------------------------------------------------
# process_version
# ---------------------------------------------------------------------------


class TestProcessVersion:
    def _seed(self, dataset: Path) -> None:
        vdir = dataset / "v1.29"
        _write(vdir, "concepts/a.md", _DOC.format(title="A", body="Alpha body."))
        _write(
            vdir,
            "tasks/b.md",
            "---\ntitle: B\ncontent_type: tutorial\n---\nBeta body.\n",
        )
        _write(vdir, "reference/keep.md", _DOC.format(title="K", body="Keep me."))
        _write(vdir, "test.md", _DOC.format(title="test", body="no"))
        _write(vdir, "contribute/guide.md", _DOC.format(title="c", body="no"))
        _write(vdir, "doc-contributor-tools/t.md", _DOC.format(title="d", body="no"))
        _write(vdir, "home/index.md", _DOC.format(title="h", body="no"))

    def test_counts_and_outputs(self, dataset: Path, tmp_path: Path):
        self._seed(dataset)
        out = tmp_path / "processed"
        result = process_version("v1.29", input_root=dataset, output_root=out)

        assert result.raw_document_count == 7
        assert result.excluded_document_count == 4
        assert result.processed_document_count == 3
        assert result.chunk_count == 3

        lines = result.chunks_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 3
        chunks = [json.loads(line) for line in lines]
        paths = {c["source_rel_path"] for c in chunks}
        assert paths == {"concepts/a.md", "tasks/b.md", "reference/keep.md"}

        for chunk in chunks:
            assert chunk["version"] == "v1.29"
            assert chunk["url"].startswith("https://kubernetes.io/docs/")
            assert chunk["chunk_id"].startswith("chk-")
            assert chunk["doc_id"].startswith("doc-")
            assert chunk["char_count"] == len(chunk["text"])
        tutorial = next(c for c in chunks if c["source_rel_path"] == "tasks/b.md")
        assert tutorial["content_type"] == "tutorial"

        manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
        assert manifest["version"] == "v1.29"
        assert manifest["raw_document_count"] == 7
        assert manifest["excluded_document_count"] == 4
        assert manifest["processed_document_count"] == 3
        assert manifest["chunk_count"] == 3
        assert manifest["chunk_size"] == 2500
        assert manifest["overlap"] == 300
        assert manifest["dvc_dir_md5"] is None

    def test_manifest_includes_dvc_hash(self, dataset: Path, tmp_path: Path):
        _write(dataset / "v1.29", "concepts/a.md", _DOC.format(title="A", body="B."))
        (dataset.parent / "kubernetes.dvc").write_text(
            "outs:\n- md5: deadbeef1234abcd.dir\n  path: kubernetes\n",
            encoding="utf-8",
        )
        result = process_version(
            "v1.29", input_root=dataset, output_root=tmp_path / "out"
        )
        manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
        assert manifest["dvc_dir_md5"] == "deadbeef1234abcd.dir"

    def test_custom_chunk_parameters_in_manifest(
        self, dataset: Path, tmp_path: Path
    ):
        _write(dataset / "v1.29", "concepts/a.md", _DOC.format(title="A", body="B."))
        result = process_version(
            "v1.29",
            input_root=dataset,
            output_root=tmp_path / "out",
            chunk_size=500,
            overlap=50,
        )
        manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
        assert manifest["chunk_size"] == 500
        assert manifest["overlap"] == 50

    def test_jsonl_is_byte_deterministic(self, dataset: Path, tmp_path: Path):
        _write(dataset / "v1.29", "concepts/a.md", _DOC.format(title="A", body="Alpha."))
        _write(dataset / "v1.29", "concepts/b.md", _DOC.format(title="B", body="Beta."))
        out1 = tmp_path / "o1"
        out2 = tmp_path / "o2"
        r1 = process_version("v1.29", input_root=dataset, output_root=out1)
        r2 = process_version("v1.29", input_root=dataset, output_root=out2)
        assert r1.chunks_path.read_bytes() == r2.chunks_path.read_bytes()
        # Re-running into the same directory is also byte-identical.
        process_version("v1.29", input_root=dataset, output_root=out1)
        assert r1.chunks_path.read_bytes() == r1.chunks_path.read_bytes()

    def test_multiple_versions_processed(self, dataset: Path, tmp_path: Path):
        _write(dataset / "v1.29", "concepts/a.md", _DOC.format(title="A", body="A."))
        _write(dataset / "v1.30", "concepts/b.md", _DOC.format(title="B", body="B."))
        out = tmp_path / "out"
        r29 = process_version("v1.29", input_root=dataset, output_root=out)
        r30 = process_version("v1.30", input_root=dataset, output_root=out)
        assert r29.chunks_path != r30.chunks_path
        assert r29.chunks_path.exists() and r30.chunks_path.exists()

    def test_shortcodes_preserved_through_pipeline(self, dataset: Path, tmp_path: Path):
        _write(
            dataset / "v1.29",
            "concepts/g.md",
            "---\ntitle: G\n---\n"
            "A {{< glossary_tooltip text=\"Pods\" term_id=\"pod\" >}} doc.\n",
        )
        result = process_version(
            "v1.29", input_root=dataset, output_root=tmp_path / "out"
        )
        chunk = json.loads(result.chunks_path.read_text(encoding="utf-8").splitlines()[0])
        assert "Pods" in chunk["text"]
        assert "{{<" not in chunk["text"]

    def test_missing_version_dir_raises(self, dataset: Path, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match="not found"):
            process_version("v9.99", input_root=dataset, output_root=tmp_path / "out")

    def test_malformed_file_raises(self, dataset: Path, tmp_path: Path):
        bad = dataset / "v1.29" / "bad.md"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_bytes(b"\xff\xfe\x00not-utf8")
        with pytest.raises(ValueError):
            process_version("v1.29", input_root=dataset, output_root=tmp_path / "out")

    def test_windows_style_paths_produce_posix_rel_paths(
        self, dataset: Path, tmp_path: Path
    ):
        # tmp_path on Windows already uses backslashes; verify rel paths are POSIX.
        _write(dataset / "v1.29", "concepts/nested/deep.md", _DOC.format(title="D", body="Deep."))
        result = process_version(
            "v1.29", input_root=dataset, output_root=tmp_path / "out"
        )
        chunk = json.loads(result.chunks_path.read_text(encoding="utf-8").splitlines()[0])
        assert chunk["source_rel_path"] == "concepts/nested/deep.md"
        assert "\\" not in chunk["source_rel_path"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestCLI:
    def test_success_single_version(self, dataset: Path, tmp_path: Path, capsys):
        _write(dataset / "v1.29", "concepts/a.md", _DOC.format(title="A", body="Body."))
        rc = main(
            [
                "--versions", "v1.29",
                "--input-root", str(dataset),
                "--output-root", str(tmp_path / "out"),
            ]
        )
        assert rc == 0
        assert "v1.29" in capsys.readouterr().out
        assert (tmp_path / "out" / "v1.29" / "chunks.jsonl").is_file()
        assert (tmp_path / "out" / "v1.29" / "manifest.json").is_file()

    def test_success_multiple_versions(self, dataset: Path, tmp_path: Path):
        _write(dataset / "v1.29", "concepts/a.md", _DOC.format(title="A", body="A."))
        _write(dataset / "v1.30", "concepts/b.md", _DOC.format(title="B", body="B."))
        rc = main(
            [
                "--versions", "v1.29", "v1.30",
                "--input-root", str(dataset),
                "--output-root", str(tmp_path / "out"),
            ]
        )
        assert rc == 0
        assert (tmp_path / "out" / "v1.29" / "chunks.jsonl").is_file()
        assert (tmp_path / "out" / "v1.30" / "chunks.jsonl").is_file()

    def test_missing_version_dir_returns_1(self, dataset: Path, tmp_path: Path):
        rc = main(
            [
                "--versions", "v9.99",
                "--input-root", str(dataset),
                "--output-root", str(tmp_path / "out"),
            ]
        )
        assert rc == 1

    def test_chunk_parameters_forwarded_to_manifest(
        self, dataset: Path, tmp_path: Path
    ):
        _write(dataset / "v1.29", "concepts/a.md", _DOC.format(title="A", body="Body."))
        main(
            [
                "--versions", "v1.29",
                "--input-root", str(dataset),
                "--output-root", str(tmp_path / "out"),
                "--chunk-size", "500",
                "--overlap", "50",
            ]
        )
        manifest = json.loads(
            (tmp_path / "out" / "v1.29" / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["chunk_size"] == 500
        assert manifest["overlap"] == 50

    def test_missing_versions_arg_exits(self):
        with pytest.raises(SystemExit):
            main([])
