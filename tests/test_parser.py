"""Tests for all_in_one.ingestion.parser.

Coverage targets
----------------
- strip_hugo_shortcodes  – angle-bracket and percent shortcode forms
- strip_html_comments    – single-line and multi-line comments
- rewrite_internal_links – plain path, .md suffix, fragment, non-/docs/ paths
- clean_body             – combined pipeline + blank-line collapsing + strip
- _decompose_path        – source-tree layout, downloaded-dataset layout,
                           Windows backslash paths, fallback
- _build_url             – source-tree and downloaded-dataset path styles
- _build_section_path    – breadcrumb never contains data/raw/kubernetes/
                           or version segment; friendly names; fallback
- ParsedDocument.section_path – delegates to _build_section_path
- parse_markdown_file    – round-trip through a real tmp file, version
                           preservation, URL generation, missing/empty title,
                           source_rel_path field
- parse_downloaded_file  – auto-extracts version; raises on wrong layout
- Windows and POSIX path compatibility throughout
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from all_in_one.ingestion.parser import (
    ParsedDocument,
    _build_section_path,
    _build_url,
    _decompose_path,
    clean_body,
    parse_downloaded_file,
    parse_markdown_file,
    rewrite_internal_links,
    strip_html_comments,
    strip_hugo_shortcodes,
)

# ---------------------------------------------------------------------------
# strip_hugo_shortcodes
# ---------------------------------------------------------------------------


class TestStripHugoShortcodes:
    def test_angle_bracket_shortcode_removed(self):
        text = "Before {{< note >}} some note {{< /note >}} After"
        assert "{{<" not in strip_hugo_shortcodes(text)
        assert "Before" in strip_hugo_shortcodes(text)
        assert "After" in strip_hugo_shortcodes(text)

    def test_percent_shortcode_removed(self):
        text = "Start {{% tabs %}} tab content {{% /tabs %}} End"
        result = strip_hugo_shortcodes(text)
        assert "{{%" not in result
        assert "Start" in result
        assert "End" in result

    def test_multiline_shortcode_removed(self):
        text = "Line1\n{{< note\n  multi\n>}}\nLine2"
        result = strip_hugo_shortcodes(text)
        assert "{{<" not in result
        assert "Line1" in result
        assert "Line2" in result

    def test_no_shortcodes_unchanged(self):
        text = "Plain markdown with **bold** and `code`."
        assert strip_hugo_shortcodes(text) == text

    def test_empty_string(self):
        assert strip_hugo_shortcodes("") == ""

    def test_multiple_shortcodes_on_same_line(self):
        text = "{{< a >}} middle {{< b >}} end"
        result = strip_hugo_shortcodes(text)
        assert "{{<" not in result
        assert "middle" in result
        assert "end" in result


# ---------------------------------------------------------------------------
# strip_html_comments
# ---------------------------------------------------------------------------


class TestStripHtmlComments:
    def test_single_line_comment_removed(self):
        text = "Before <!-- hidden --> After"
        result = strip_html_comments(text)
        assert "<!--" not in result
        assert "Before" in result
        assert "After" in result

    def test_multiline_comment_removed(self):
        text = "Start\n<!--\nThis is a\nmultiline comment\n-->\nEnd"
        result = strip_html_comments(text)
        assert "<!--" not in result
        assert "Start" in result
        assert "End" in result

    def test_no_comments_unchanged(self):
        text = "Normal **markdown** text."
        assert strip_html_comments(text) == text

    def test_empty_string(self):
        assert strip_html_comments("") == ""

    def test_multiple_comments_all_removed(self):
        text = "A <!-- one --> B <!-- two --> C"
        result = strip_html_comments(text)
        assert "<!--" not in result
        assert "A" in result
        assert "B" in result
        assert "C" in result


# ---------------------------------------------------------------------------
# rewrite_internal_links
# ---------------------------------------------------------------------------


class TestRewriteInternalLinks:
    def test_plain_path_rewritten(self):
        text = "[Pods](/docs/concepts/workloads/pods/)"
        result = rewrite_internal_links(text)
        assert "](https://kubernetes.io/docs/concepts/workloads/pods/)" in result

    def test_md_suffix_stripped(self):
        text = "[Overview](/docs/concepts/overview.md)"
        result = rewrite_internal_links(text)
        assert "](https://kubernetes.io/docs/concepts/overview)" in result
        assert ".md" not in result

    def test_fragment_preserved(self):
        text = "[cgroups](/docs/concepts/architecture/cgroups.md#what-are-cgroups)"
        result = rewrite_internal_links(text)
        assert (
            "](https://kubernetes.io/docs/concepts/architecture/cgroups#what-are-cgroups)"
            in result
        )

    def test_fragment_without_md_preserved(self):
        text = "[section](/docs/tasks/run-application/run-stateless-application-deployment/#scaling)"
        result = rewrite_internal_links(text)
        assert "#scaling" in result
        assert result.startswith("[section](https://kubernetes.io")

    def test_non_docs_link_untouched(self):
        text = "[Blog](/blog/2024/01/example/)"
        result = rewrite_internal_links(text)
        assert result == text

    def test_external_link_untouched(self):
        text = "[External](https://example.com/page)"
        result = rewrite_internal_links(text)
        assert result == text

    def test_multiple_links_all_rewritten(self):
        text = (
            "See [Pods](/docs/concepts/pods.md) "
            "and [Services](/docs/concepts/services.md)."
        )
        result = rewrite_internal_links(text)
        assert "](https://kubernetes.io/docs/concepts/pods)" in result
        assert "](https://kubernetes.io/docs/concepts/services)" in result

    def test_md_not_removed_from_middle_of_path(self):
        text = "[cmd](/docs/reference/cmd/kubectl/)"
        result = rewrite_internal_links(text)
        assert "cmd" in result
        assert "/docs/reference/cmd/kubectl/" in result

    def test_empty_string(self):
        assert rewrite_internal_links("") == ""


# ---------------------------------------------------------------------------
# clean_body
# ---------------------------------------------------------------------------


class TestCleanBody:
    def test_shortcodes_removed(self):
        text = "Start\n{{< note >}}A note{{< /note >}}\nEnd"
        result = clean_body(text)
        assert "{{<" not in result

    def test_html_comments_removed(self):
        text = "<!-- editorial -->\nContent"
        result = clean_body(text)
        assert "<!--" not in result
        assert "Content" in result

    def test_internal_links_rewritten(self):
        text = "See [Pods](/docs/concepts/pods.md)."
        result = clean_body(text)
        assert "kubernetes.io" in result

    def test_excessive_blank_lines_collapsed(self):
        text = "Para1\n\n\n\n\nPara2"
        result = clean_body(text)
        assert "\n\n\n" not in result
        assert "Para1" in result
        assert "Para2" in result

    def test_leading_trailing_whitespace_stripped(self):
        text = "\n\n  Hello world  \n\n"
        result = clean_body(text)
        assert result == result.strip()
        assert "Hello world" in result

    def test_empty_string_returns_empty(self):
        assert clean_body("") == ""

    def test_all_transformations_applied_together(self):
        text = textwrap.dedent(
            """\


            {{< note >}}ignore{{< /note >}}

            <!-- drop this -->


            See [Pods](/docs/concepts/pods.md#overview).


            """
        )
        result = clean_body(text)
        assert "{{<" not in result
        assert "<!--" not in result
        assert "kubernetes.io" in result
        assert "#overview" in result
        assert "\n\n\n" not in result
        assert result == result.strip()


# ---------------------------------------------------------------------------
# _decompose_path
# ---------------------------------------------------------------------------


class TestDecomposePath:
    def test_source_tree_posix(self):
        rel, ver = _decompose_path("content/en/docs/concepts/pods.md")
        assert rel == "concepts/pods.md"
        assert ver is None

    def test_source_tree_nested(self):
        rel, ver = _decompose_path("content/en/docs/concepts/architecture/nodes.md")
        assert rel == "concepts/architecture/nodes.md"
        assert ver is None

    def test_downloaded_dataset_posix(self):
        rel, ver = _decompose_path("data/raw/kubernetes/v1.29/concepts/pods.md")
        assert rel == "concepts/pods.md"
        assert ver == "v1.29"

    def test_downloaded_dataset_nested(self):
        rel, ver = _decompose_path("data/raw/kubernetes/v1.30/concepts/architecture/nodes.md")
        assert rel == "concepts/architecture/nodes.md"
        assert ver == "v1.30"

    def test_downloaded_dataset_windows_backslash(self):
        rel, ver = _decompose_path(r"data\raw\kubernetes\v1.29\concepts\pods.md")
        assert rel == "concepts/pods.md"
        assert ver == "v1.29"

    def test_source_tree_windows_backslash(self):
        rel, ver = _decompose_path(r"content\en\docs\concepts\architecture\nodes.md")
        assert rel == "concepts/architecture/nodes.md"
        assert ver is None

    def test_absolute_downloaded_path(self):
        # Absolute paths (from tmp_path in tests) still work if they contain
        # the recognised segment anywhere in the path.
        path = "/home/user/project/data/raw/kubernetes/v1.31/tasks/run.md"
        rel, ver = _decompose_path(path)
        assert rel == "tasks/run.md"
        assert ver == "v1.31"

    def test_absolute_source_tree_path(self):
        path = "/home/user/website/content/en/docs/tutorials/hello.md"
        rel, ver = _decompose_path(path)
        assert rel == "tutorials/hello.md"
        assert ver is None

    def test_fallback_unrecognised_path(self):
        rel, ver = _decompose_path("random/path/file.md")
        assert isinstance(rel, str)
        assert ver is None


# ---------------------------------------------------------------------------
# _build_url
# ---------------------------------------------------------------------------


class TestBuildUrl:
    def test_source_tree_url(self):
        url = _build_url("content/en/docs/concepts/pods.md")
        assert url == "https://kubernetes.io/docs/concepts/pods"

    def test_downloaded_dataset_url(self):
        url = _build_url("data/raw/kubernetes/v1.29/concepts/pods.md")
        assert url == "https://kubernetes.io/docs/concepts/pods"

    def test_source_tree_and_dataset_produce_same_url(self):
        url_src = _build_url("content/en/docs/concepts/architecture/nodes.md")
        url_dl = _build_url("data/raw/kubernetes/v1.30/concepts/architecture/nodes.md")
        assert url_src == url_dl

    def test_no_md_suffix_in_url(self):
        url = _build_url("data/raw/kubernetes/v1.29/concepts/pods.md")
        assert not url.endswith(".md")

    def test_no_version_in_url(self):
        url = _build_url("data/raw/kubernetes/v1.29/concepts/pods.md")
        assert "v1.29" not in url

    def test_no_data_raw_in_url(self):
        # The dataset storage path segments "data" and "raw" must not appear
        # in the generated URL.  "kubernetes" is part of the hostname so it
        # will always be present; we only check the URL path component.
        url = _build_url("data/raw/kubernetes/v1.29/concepts/pods.md")
        path = url.split("kubernetes.io", 1)[1]  # everything after the host
        assert "data" not in path
        assert "raw" not in path
        assert "v1.29" not in path

    def test_windows_path_downloaded_dataset(self):
        url = _build_url(r"data\raw\kubernetes\v1.29\concepts\pods.md")
        assert url == "https://kubernetes.io/docs/concepts/pods"

    def test_windows_path_source_tree(self):
        url = _build_url(r"content\en\docs\concepts\architecture\nodes.md")
        assert url == "https://kubernetes.io/docs/concepts/architecture/nodes"

    def test_nested_path_preserved(self):
        url = _build_url("data/raw/kubernetes/v1.31/concepts/architecture/cgroups.md")
        assert "concepts/architecture/cgroups" in url


# ---------------------------------------------------------------------------
# _build_section_path
# ---------------------------------------------------------------------------


class TestBuildSectionPath:
    def test_source_tree_concepts(self):
        result = _build_section_path("content/en/docs/concepts/architecture/cgroups.md", "About cgroup v2")
        assert result == "Concepts > Architecture > About cgroup v2"

    def test_downloaded_dataset_concepts(self):
        result = _build_section_path(
            "data/raw/kubernetes/v1.29/concepts/architecture/cgroups.md", "About cgroup v2"
        )
        assert result == "Concepts > Architecture > About cgroup v2"

    def test_source_and_dataset_produce_same_breadcrumb(self):
        src = _build_section_path("content/en/docs/tasks/run-app/deploy.md", "Deploy")
        dl = _build_section_path("data/raw/kubernetes/v1.30/tasks/run-app/deploy.md", "Deploy")
        assert src == dl

    def test_no_data_in_breadcrumb(self):
        result = _build_section_path("data/raw/kubernetes/v1.29/concepts/pods.md", "Pods")
        assert "data" not in result.lower()
        assert "raw" not in result.lower()
        assert "kubernetes" not in result.lower()

    def test_no_version_in_breadcrumb(self):
        result = _build_section_path("data/raw/kubernetes/v1.29/concepts/pods.md", "Pods")
        assert "v1.29" not in result

    def test_tasks_prefix_resolved(self):
        result = _build_section_path("content/en/docs/tasks/run-application/run.md", "Run")
        assert result.startswith("Tasks")

    def test_tutorials_prefix_resolved(self):
        result = _build_section_path("content/en/docs/tutorials/hello.md", "Hello")
        assert result.startswith("Tutorials")

    def test_troubleshoot_prefix_resolved(self):
        result = _build_section_path("content/en/docs/troubleshoot/faq.md", "FAQ")
        assert result.startswith("Troubleshooting")

    def test_unknown_top_level_dir_title_cased(self):
        result = _build_section_path("content/en/docs/reference/api-overview.md", "API Overview")
        assert "Reference" in result

    def test_hyphenated_dir_title_cased(self):
        result = _build_section_path("content/en/docs/set-up/install.md", "Install")
        assert "Set Up" in result

    def test_title_appended_as_last_crumb(self):
        result = _build_section_path("content/en/docs/concepts/workloads/pods.md", "Pods")
        assert result.endswith("Pods")

    def test_missing_title_no_trailing_separator(self):
        result = _build_section_path("content/en/docs/concepts/workloads/pods.md", "")
        assert not result.endswith(" > ")
        assert not result.endswith(">")

    def test_no_content_en_docs_prefix_fallback(self):
        result = _build_section_path("random/path/file.md", "Title")
        assert isinstance(result, str)
        assert "Title" in result

    def test_windows_path_source_tree(self):
        result = _build_section_path(
            r"content\en\docs\concepts\architecture\nodes.md", "Nodes"
        )
        assert "Concepts" in result
        assert "Nodes" in result

    def test_windows_path_downloaded_dataset(self):
        result = _build_section_path(
            r"data\raw\kubernetes\v1.29\concepts\architecture\nodes.md", "Nodes"
        )
        assert "Concepts" in result
        assert "Nodes" in result
        assert "v1.29" not in result
        assert "data" not in result.lower()


# ---------------------------------------------------------------------------
# ParsedDocument.section_path (via _build_section_path delegation)
# ---------------------------------------------------------------------------


class TestSectionPath:
    def _make_doc(self, doc_path: str, title: str = "") -> ParsedDocument:
        rel, _ver = _decompose_path(doc_path)
        return ParsedDocument(
            version="v1.29",
            doc_path=doc_path,
            source_rel_path=rel,
            url="https://kubernetes.io/docs/example",
            title=title,
        )

    def test_concepts_prefix_resolved(self):
        doc = self._make_doc("content/en/docs/concepts/architecture/cgroups.md", "About cgroup v2")
        assert doc.section_path == "Concepts > Architecture > About cgroup v2"

    def test_tasks_prefix_resolved(self):
        doc = self._make_doc("content/en/docs/tasks/run-application/run-stateless.md", "Run App")
        assert doc.section_path.startswith("Tasks")

    def test_tutorials_prefix_resolved(self):
        doc = self._make_doc("content/en/docs/tutorials/hello-world.md", "Hello")
        assert doc.section_path.startswith("Tutorials")

    def test_troubleshoot_prefix_resolved(self):
        doc = self._make_doc("content/en/docs/troubleshoot/faq.md", "FAQ")
        assert doc.section_path.startswith("Troubleshooting")

    def test_unknown_top_level_dir_title_cased(self):
        doc = self._make_doc("content/en/docs/reference/api-overview.md", "API Overview")
        assert "Reference" in doc.section_path

    def test_hyphenated_dir_title_cased(self):
        doc = self._make_doc("content/en/docs/set-up/install.md", "Install")
        assert "Set Up" in doc.section_path

    def test_title_appended_as_last_crumb(self):
        doc = self._make_doc("content/en/docs/concepts/workloads/pods.md", "Pods")
        assert doc.section_path.endswith("Pods")

    def test_missing_title_no_trailing_separator(self):
        doc = self._make_doc("content/en/docs/concepts/workloads/pods.md", "")
        assert not doc.section_path.endswith(" > ")
        assert not doc.section_path.endswith(">")

    def test_no_content_en_docs_prefix(self):
        doc = self._make_doc("random/path/file.md", "Title")
        result = doc.section_path
        assert isinstance(result, str)
        assert "Title" in result

    def test_windows_path_handled(self):
        doc = self._make_doc(r"content\en\docs\concepts\architecture\nodes.md", "Nodes")
        result = doc.section_path
        assert "Concepts" in result
        assert "Nodes" in result

    def test_downloaded_dataset_path_no_data_in_breadcrumb(self):
        doc = self._make_doc(
            "data/raw/kubernetes/v1.29/concepts/architecture/nodes.md", "Nodes"
        )
        result = doc.section_path
        assert "data" not in result.lower()
        assert "v1.29" not in result
        assert "Concepts" in result
        assert "Nodes" in result


# ---------------------------------------------------------------------------
# parse_markdown_file  (round-trip tests via tmp_path)
# ---------------------------------------------------------------------------


class TestParseMarkdownFile:
    def _write(self, tmp_path: Path, rel: str, content: str) -> Path:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    # -- version preservation ------------------------------------------------

    def test_version_preserved(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/pods.md",
            "---\ntitle: Pods\n---\nBody text.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert doc.version == "v1.29"

    def test_different_version_preserved(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/pods.md",
            "---\ntitle: Pods\n---\nBody text.",
        )
        doc = parse_markdown_file(str(p), "v1.31")
        assert doc.version == "v1.31"

    # -- source_rel_path -----------------------------------------------------

    def test_source_rel_path_source_tree_layout(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/pods.md",
            "---\ntitle: Pods\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert doc.source_rel_path == "concepts/pods.md"

    def test_source_rel_path_downloaded_layout(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "data/raw/kubernetes/v1.29/concepts/workloads/pods.md",
            "---\ntitle: Pods\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert doc.source_rel_path == "concepts/workloads/pods.md"

    # -- title extraction ----------------------------------------------------

    def test_title_extracted_from_front_matter(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/pods.md",
            "---\ntitle: Pods\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert doc.title == "Pods"

    def test_missing_title_defaults_to_empty_string(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/pods.md",
            "---\nweight: 10\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert doc.title == ""

    def test_null_title_treated_as_empty(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/pods.md",
            "---\ntitle:\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert doc.title == ""

    # -- metadata / front_matter ---------------------------------------------

    def test_front_matter_metadata_preserved(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/pods.md",
            "---\ntitle: Pods\nweight: 20\nreviewers:\n  - alice\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert doc.front_matter["weight"] == 20
        assert doc.front_matter["reviewers"] == ["alice"]

    def test_no_front_matter_produces_empty_dict(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/pods.md",
            "Just a plain markdown body, no front matter.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert doc.front_matter == {}

    # -- body cleaning -------------------------------------------------------

    def test_body_shortcodes_cleaned(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/pods.md",
            "---\ntitle: Pods\n---\n{{< note >}}A note.{{< /note >}}\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert "{{<" not in doc.body

    def test_body_html_comments_cleaned(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/pods.md",
            "---\ntitle: Pods\n---\n<!-- hidden -->\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert "<!--" not in doc.body

    def test_body_links_rewritten(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/pods.md",
            "---\ntitle: Pods\n---\nSee [Services](/docs/concepts/services.md).",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert "kubernetes.io" in doc.body
        assert ".md" not in doc.body

    def test_empty_body_allowed(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/pods.md",
            "---\ntitle: Pods\n---\n",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert doc.body == ""

    # -- URL generation – source-tree layout ---------------------------------

    def test_url_contains_kubernetes_io(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/architecture/cgroups.md",
            "---\ntitle: cgroups\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert doc.url.startswith("https://kubernetes.io")

    def test_url_no_md_suffix(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/architecture/cgroups.md",
            "---\ntitle: cgroups\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert not doc.url.endswith(".md")

    def test_url_contains_path_after_docs_prefix(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/architecture/cgroups.md",
            "---\ntitle: cgroups\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert "concepts/architecture/cgroups" in doc.url

    def test_url_does_not_contain_content_en_docs(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/architecture/cgroups.md",
            "---\ntitle: cgroups\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert "content/en/docs" not in doc.url

    # -- URL generation – downloaded-dataset layout --------------------------

    def test_downloaded_path_url_correct(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "data/raw/kubernetes/v1.29/concepts/workloads/pods.md",
            "---\ntitle: Pods\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert doc.url == "https://kubernetes.io/docs/concepts/workloads/pods"

    def test_downloaded_path_url_no_version(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "data/raw/kubernetes/v1.29/concepts/workloads/pods.md",
            "---\ntitle: Pods\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert "v1.29" not in doc.url

    def test_downloaded_path_url_no_data_raw(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "data/raw/kubernetes/v1.29/concepts/workloads/pods.md",
            "---\ntitle: Pods\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert "data" not in doc.url
        assert "raw" not in doc.url

    def test_source_and_downloaded_paths_produce_same_url(self, tmp_path: Path):
        p_src = self._write(
            tmp_path,
            "content/en/docs/concepts/architecture/nodes.md",
            "---\ntitle: Nodes\n---\nBody.",
        )
        p_dl = self._write(
            tmp_path,
            "data/raw/kubernetes/v1.30/concepts/architecture/nodes.md",
            "---\ntitle: Nodes\n---\nBody.",
        )
        doc_src = parse_markdown_file(str(p_src), "v1.29")
        doc_dl = parse_markdown_file(str(p_dl), "v1.30")
        assert doc_src.url == doc_dl.url

    # -- section_path via full round-trip ------------------------------------

    def test_section_path_via_round_trip_source_tree(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/architecture/cgroups.md",
            "---\ntitle: About cgroup v2\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert "Concepts" in doc.section_path
        assert "About cgroup v2" in doc.section_path

    def test_section_path_via_round_trip_downloaded(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "data/raw/kubernetes/v1.29/concepts/architecture/cgroups.md",
            "---\ntitle: About cgroup v2\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert "Concepts" in doc.section_path
        assert "About cgroup v2" in doc.section_path
        assert "v1.29" not in doc.section_path
        assert "data" not in doc.section_path.lower()

    def test_section_path_no_title_still_valid(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/tasks/administer-cluster/namespaces.md",
            "---\nweight: 5\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert "Tasks" in doc.section_path
        assert isinstance(doc.section_path, str)


# ---------------------------------------------------------------------------
# parse_downloaded_file
# ---------------------------------------------------------------------------


class TestParseDownloadedFile:
    def _write(self, tmp_path: Path, rel: str, content: str) -> Path:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def test_version_extracted_from_path(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "data/raw/kubernetes/v1.29/concepts/pods.md",
            "---\ntitle: Pods\n---\nBody.",
        )
        doc = parse_downloaded_file(str(p))
        assert doc.version == "v1.29"

    def test_version_extracted_v1_31(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "data/raw/kubernetes/v1.31/tasks/run.md",
            "---\ntitle: Run\n---\nBody.",
        )
        doc = parse_downloaded_file(str(p))
        assert doc.version == "v1.31"

    def test_url_correct(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "data/raw/kubernetes/v1.30/concepts/workloads/pods.md",
            "---\ntitle: Pods\n---\nBody.",
        )
        doc = parse_downloaded_file(str(p))
        assert doc.url == "https://kubernetes.io/docs/concepts/workloads/pods"

    def test_non_dataset_path_raises(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/pods.md",
            "---\ntitle: Pods\n---\nBody.",
        )
        with pytest.raises(ValueError, match="Cannot extract version"):
            parse_downloaded_file(str(p))

    def test_source_rel_path_set(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "data/raw/kubernetes/v1.29/tasks/run-app/deploy.md",
            "---\ntitle: Deploy\n---\nBody.",
        )
        doc = parse_downloaded_file(str(p))
        assert doc.source_rel_path == "tasks/run-app/deploy.md"


# ---------------------------------------------------------------------------
# Hugo shortcode preservation: glossary_tooltip, heading, code shortcodes
# ---------------------------------------------------------------------------


class TestGlossaryTooltip:
    def test_text_attr_preserved(self):
        result = strip_hugo_shortcodes(
            'A {{< glossary_tooltip text="Pods" term_id="pod" >}} here'
        )
        assert result == "A Pods here"

    def test_term_id_fallback_when_no_text(self):
        result = strip_hugo_shortcodes('{{< glossary_tooltip term_id="StatefulSet" >}}')
        assert result == "StatefulSet"

    def test_percent_delimiter(self):
        result = strip_hugo_shortcodes(
            '{{% glossary_tooltip text="Service" term_id="service" %}}'
        )
        assert result == "Service"

    def test_multiple_inline(self):
        text = (
            '{{< glossary_tooltip text="Nodes" term_id="node" >}}, '
            '{{< glossary_tooltip text="Pods" term_id="pod" >}}'
        )
        assert strip_hugo_shortcodes(text) == "Nodes, Pods"

    def test_empty_when_no_text_or_term_id(self):
        assert strip_hugo_shortcodes("{{< glossary_tooltip >}}") == ""

    def test_reversed_attr_order(self):
        result = strip_hugo_shortcodes(
            '{{< glossary_tooltip term_id="pod" text="Pods" >}}'
        )
        assert result == "Pods"


class TestHeadingShortcode:
    @pytest.mark.parametrize(
        "heading_id,expected",
        [
            ("whatsnext", "What's next"),
            ("objectives", "Objectives"),
            ("prerequisites", "Prerequisites"),
            ("cleanup", "Cleanup"),
            ("seealso", "See also"),
            ("synopsis", "Synopsis"),
            ("options", "Options"),
            ("envvars", "Environment variables"),
        ],
    )
    def test_known_heading_ids(self, heading_id: str, expected: str):
        text = '## {{% heading "' + heading_id + '" %}}'
        assert strip_hugo_shortcodes(text) == f"## {expected}"

    def test_heading_level_preserved(self):
        result = strip_hugo_shortcodes('### {{% heading "prerequisites" %}}')
        assert result == "### Prerequisites"

    def test_unknown_id_falls_back_to_title_case(self):
        result = strip_hugo_shortcodes('{{% heading "custom-section" %}}')
        assert result == "Custom Section"

    def test_angle_delimiter_heading(self):
        assert strip_hugo_shortcodes('{{< heading "cleanup" >}}') == "Cleanup"

    def test_heading_without_id_removed(self):
        assert strip_hugo_shortcodes("{{% heading %}}") == ""


class TestCodeShortcodes:
    def test_code_sample_unresolved_keeps_filename(self):
        result = strip_hugo_shortcodes(
            '{{% code_sample file="application/guestbook/x.yaml" %}}'
        )
        assert "application/guestbook/x.yaml" in result
        assert "Code sample" in result

    def test_code_shortcode_unresolved_keeps_filename(self):
        result = strip_hugo_shortcodes(
            '{{< code language="yaml" file="secret/x.yaml" >}}'
        )
        assert "secret/x.yaml" in result

    def test_codenew_unresolved_keeps_filename(self):
        result = strip_hugo_shortcodes('{{% codenew file="a/b.yaml" %}}')
        assert "a/b.yaml" in result

    def test_unresolved_placeholder_is_explicit(self):
        result = strip_hugo_shortcodes('{{% code_sample file="foo/bar.yaml" %}}')
        assert "not available" in result

    def test_resolved_via_content_en_examples(self, tmp_path: Path):
        example = (
            tmp_path / "content" / "en" / "examples" / "configmap" / "cm.yaml"
        )
        example.parent.mkdir(parents=True)
        example.write_text("apiVersion: v1\nkind: ConfigMap\n", encoding="utf-8")
        doc = tmp_path / "content" / "en" / "docs" / "tasks" / "x.md"
        result = strip_hugo_shortcodes(
            '{{% code_sample language="yaml" file="configmap/cm.yaml" %}}',
            doc_path=str(doc),
        )
        assert "apiVersion: v1" in result
        assert "kind: ConfigMap" in result
        assert "```yaml" in result
        assert "configmap/cm.yaml" in result

    def test_resolved_via_downloaded_examples_dir(self, tmp_path: Path):
        example = (
            tmp_path
            / "data"
            / "raw"
            / "kubernetes"
            / "v1.29"
            / "examples"
            / "web"
            / "web.yaml"
        )
        example.parent.mkdir(parents=True)
        example.write_text("kind: Pod\n", encoding="utf-8")
        doc = (
            tmp_path
            / "data"
            / "raw"
            / "kubernetes"
            / "v1.29"
            / "tutorials"
            / "x.md"
        )
        result = strip_hugo_shortcodes(
            '{{% code_sample file="web/web.yaml" %}}',
            doc_path=str(doc),
        )
        assert "kind: Pod" in result
        assert "web/web.yaml" in result

    def test_resolved_relative_to_doc(self, tmp_path: Path):
        sample = tmp_path / "docs" / "sample.yaml"
        sample.parent.mkdir(parents=True)
        sample.write_text("key: value\n", encoding="utf-8")
        doc = tmp_path / "docs" / "page.md"
        result = strip_hugo_shortcodes(
            '{{% code_sample file="sample.yaml" %}}',
            doc_path=str(doc),
        )
        assert "key: value" in result

    def test_language_inferred_from_extension(self, tmp_path: Path):
        sample = tmp_path / "docs" / "worker.py"
        sample.parent.mkdir(parents=True)
        sample.write_text("print('hi')\n", encoding="utf-8")
        doc = tmp_path / "docs" / "page.md"
        result = strip_hugo_shortcodes(
            '{{% code file="worker.py" %}}',
            doc_path=str(doc),
        )
        assert "```python" in result

    def test_parse_markdown_file_preserves_code_reference(self, tmp_path: Path):
        p = tmp_path / "data" / "raw" / "kubernetes" / "v1.29" / "tasks" / "x.md"
        p.parent.mkdir(parents=True)
        p.write_text(
            "---\ntitle: X\n---\n{{% code_sample file=\"a/b.yaml\" %}}",
            encoding="utf-8",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert "a/b.yaml" in doc.body
        assert "{{%" not in doc.body

    def test_hugo_comment_shortcode_still_removed(self):
        result = strip_hugo_shortcodes("{{%/* code_sample file=\"x.yaml\" */%}}")
        assert result == ""

