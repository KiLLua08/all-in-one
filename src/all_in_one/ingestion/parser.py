"""Markdown parser for Kubernetes documentation.

Design decisions:
- Uses `python-frontmatter` so YAML front matter is separated from the body.
- Hugo shortcodes (`{{< ... >}}`) are stripped sensibly: they are control
  constructs for the Hugo site generator and carry no value for an LLM.
- HTML comments (`<!-- ... -->`) are dropped because they are editorial notes,
  not content.
- Internal markdown links are rewritten to absolute kubernetes.io URLs so the
  chunks can be consumed without the Hugo build context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import frontmatter

# Regex for Hugo shortcodes: {{< ... >}} and {{% ... %}}
_SHORTCODE_RE = re.compile(r"\{\{<.*?>\}\}|\{\{%.*?%\}\}", re.DOTALL)
# Regex for HTML comments
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
# Regex for internal markdown links: [text](/docs/...)
_MD_LINK_RE = re.compile(r"\]\((/docs/[^)]+)\)")


def strip_hugo_shortcodes(text: str) -> str:
    """Remove Hugo shortcodes from the text."""
    return _SHORTCODE_RE.sub("", text)


def strip_html_comments(text: str) -> str:
    """Remove HTML comments from the text."""
    return _COMMENT_RE.sub("", text)


def rewrite_internal_links(text: str, version: str) -> str:
    """Rewrite internal markdown links to absolute kubernetes.io URLs.

    Example: [Pods](/docs/concepts/overview.md) -> [Pods](https://kubernetes.io/docs/concepts/overview)
    """
    base = "https://kubernetes.io"

    def _replace(match: re.Match) -> str:
        path = match.group(1)
        # Strip .md suffix and trailing fragments
        path = path.replace(".md", "")
        path = path.split("#")[0]
        return f"]({base}{path})"

    return _MD_LINK_RE.sub(_replace, text)


def clean_body(text: str, version: str) -> str:
    """Apply all body-cleaning transformations."""
    text = strip_hugo_shortcodes(text)
    text = strip_html_comments(text)
    text = rewrite_internal_links(text, version)
    # Collapse excessive blank lines left by shortcode removal
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


@dataclass
class ParsedDocument:
    """A single parsed Kubernetes documentation page."""

    version: str
    doc_path: str
    url: str
    title: str
    front_matter: dict = field(default_factory=dict)
    body: str = ""

    @property
    def section_path(self) -> str:
        """Derive the logical section path from the doc path.

        e.g. content/en/docs/concepts/architecture/cgroups.md
             -> Concepts > Architecture > About cgroup v2
        """
        rel = self.doc_path
        # Remove content/en/docs/ prefix
        prefix = "content/en/docs/"
        if rel.startswith(prefix):
            rel = rel[len(prefix):]
        parts = rel.split("/")
        # Drop the filename
        if parts:
            parts = parts[:-1]
        # Map top-level dir to friendly name
        friendly = {
            "concepts": "Concepts",
            "tasks": "Tasks",
            "tutorials": "Tutorials",
            "troubleshoot": "Troubleshooting",
        }
        named = [friendly.get(p, p.replace("-", " ").title()) for p in parts]
        if self.title:
            named.append(self.title)
        return " > ".join(named)


def parse_markdown_file(path: str, version: str) -> ParsedDocument:
    """Parse a single markdown file into a ParsedDocument."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    post = frontmatter.loads(raw)
    metadata = dict(post.metadata)
    title = metadata.get("title", "")
    body = clean_body(post.content, version)

    # Build the canonical kubernetes.io URL from the doc path
    rel = path
    prefix = "content/en/docs/"
    if prefix in rel:
        rel = rel.split(prefix, 1)[1]
    rel = rel.replace(".md", "")
    url = f"https://kubernetes.io/docs/{rel}"

    return ParsedDocument(
        version=version,
        doc_path=path,
        url=url,
        title=title,
        front_matter=metadata,
        body=body,
    )