"""Tests for all_in_one.ingestion.parser.

Coverage targets
----------------
- strip_hugo_shortcodes  – angle-bracket and percent shortcode forms
- strip_html_comments    – single-line and multi-line comments
- rewrite_internal_links – plain path, .md suffix, fragment, non-/docs/ paths
- clean_body             – combined pipeline + blank-line collapsing + strip
- ParsedDocument.section_path – prefix removal, friendly names, Windows paths
- parse_markdown_file    – round-trip through a real tmp file, version
                           preservation, URL generation, missing/empty title
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from all_in_one.ingestion.parser import (
    ParsedDocument,
    clean_body,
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
        assert "](https://kubernetes.io/docs/concepts/architecture/cgroups#what-are-cgroups)" in result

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
        # A path segment named "cmd" should not be mutilated.
        text = "[cmd](/docs/reference/cmd/kubectl/)"
        result = rewrite_internal_links(text)
        assert "cmd" in result
        # The path does not end in .md, so nothing should be stripped.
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
# ParsedDocument.section_path
# ---------------------------------------------------------------------------


class TestSectionPath:
    def _make_doc(self, doc_path: str, title: str = "") -> ParsedDocument:
        return ParsedDocument(
            version="v1.29",
            doc_path=doc_path,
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
        # Fallback: path without the expected prefix still produces a result
        doc = self._make_doc("random/path/file.md", "Title")
        result = doc.section_path
        assert isinstance(result, str)
        assert "Title" in result

    def test_windows_path_handled(self):
        # Simulate a path with Windows separators stored as a string
        doc = self._make_doc(
            r"content\en\docs\concepts\architecture\nodes.md", "Nodes"
        )
        result = doc.section_path
        # Should contain "Concepts" (after normalising backslashes via Path)
        assert "Concepts" in result
        assert "Nodes" in result


# ---------------------------------------------------------------------------
# parse_markdown_file  (round-trip tests via tmp_path)
# ---------------------------------------------------------------------------


class TestParseMarkdownFile:
    def _write(self, tmp_path: Path, rel: str, content: str) -> Path:
        """Write *content* to a file at *tmp_path / rel*, creating parents."""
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
        # YAML `title:` with no value parses as None in python-frontmatter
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

    # -- URL generation ------------------------------------------------------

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

    # -- section_path via full round-trip ------------------------------------

    def test_section_path_via_round_trip(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/concepts/architecture/cgroups.md",
            "---\ntitle: About cgroup v2\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert "Concepts" in doc.section_path
        assert "About cgroup v2" in doc.section_path

    def test_section_path_no_title_still_valid(self, tmp_path: Path):
        p = self._write(
            tmp_path,
            "content/en/docs/tasks/administer-cluster/namespaces.md",
            "---\nweight: 5\n---\nBody.",
        )
        doc = parse_markdown_file(str(p), "v1.29")
        assert "Tasks" in doc.section_path
        assert isinstance(doc.section_path, str)
