# LEARNING LOG

## Phase 1: Setup
**Built:** Project structure, configuration files, and CI pipeline.
**Why:**
- **Src layout:** Prevents accidental imports of development modules and ensures the package is testable as installed.
- **Pydantic/FastAPI:** Standard modern stack for type safety and high-performance APIs.
- **Conventional Commits:** Ensures the project history is readable for teachers/reviewers, showing incremental progress.
- **Mermaid in README:** Provides an immediate mental model for anyone reviewing the repository.

## Phase 2: Parser Hardening and Test Coverage

**Built:** Comprehensive automated tests for the Markdown ingestion parser
(`tests/test_parser.py`) and correctness fixes to the parser itself
(`src/all_in_one/ingestion/parser.py`).

### What was implemented

**Parser fixes and improvements (`parser.py`):**

- **Windows path handling.** `_build_url` and `_build_section_path` now call
  `Path(doc_path).as_posix()` before string operations, so backslash-separated
  paths received on Windows produce correct forward-slash URLs and breadcrumbs.
  Previously, `section_path` split on `/` and would return a single unsplit
  segment on Windows, silently producing wrong output.

- **Fragment preservation in link rewriting.** The original `rewrite_internal_links`
  called `.split("#")[0]`, which silently discarded URL fragments such as
  `#what-are-cgroups`. The fix splits the fragment off, strips `.md` from the
  path component only, then reassembles `path + fragment`. Fragments in the
  rewritten URL remain valid anchor references.

- **`.md` only stripped as a suffix.** The original used `.replace(".md", "")`,
  which would corrupt any path segment containing the letters "md" adjacent to a
  dot (e.g. a hypothetical `/docs/reference/cmd.md-tools/` would lose "md" mid-
  path). Both `_replace` (inside link rewriting) and `_build_url` now use
  `str.removesuffix(".md")`, which only removes the extension when it is the
  final four characters of the string.

- **Unused `version` parameter removed from `rewrite_internal_links` and
  `clean_body`.** The `version` parameter had no effect on either function.
  Keeping it was misleading. The `version` is accepted at the `parse_markdown_file`
  boundary (for caller compatibility) and stored on `ParsedDocument`; the module
  docstring now explains why it is not embedded in URLs (the canonical
  kubernetes.io URL scheme does not encode version in the path).

- **`None` title guard.** YAML `title:` with no value parses as `None` via
  `python-frontmatter`. The assignment `title = metadata.get("title", "") or ""`
  converts both `None` and absent keys to an empty string, preventing downstream
  `AttributeError` when `title` is used in string operations.

- **`_build_url` and `_build_section_path` extracted as module-level helpers.**
  Previously this logic lived inline in `parse_markdown_file` and as a property
  body, making it untestable in isolation. Extracting them allows unit tests to
  verify URL and section-path logic without touching the filesystem.

- **Shortcode regex tightened.** The original `r"\{\{<.*?>\}\}|\{\{%.*?%\}\}"`
  used two alternations. The replacement `r"\{\{[<%].*?[>%]\}\}"` is equivalent
  but more compact and was verified to still match both `{{< >}}` and `{{% %}}`.

**Test suite (`tests/test_parser.py`) — 54 new tests across 5 classes:**

| Class | Tests | What is covered |
|---|---|---|
| `TestStripHugoShortcodes` | 6 | Angle-bracket form, percent form, multiline, no-op, empty, multiple on one line |
| `TestStripHtmlComments` | 5 | Single-line, multiline, no-op, empty, multiple |
| `TestRewriteInternalLinks` | 9 | Plain path, `.md` suffix, fragment, fragment without `.md`, non-`/docs/` link, external link, multiple links, mid-path `cmd` safety, empty |
| `TestCleanBody` | 7 | Each transformation in isolation + combined pipeline + blank-line collapse + strip |
| `TestSectionPath` | 10 | Each friendly-name mapping, title casing of hyphenated dirs, title as last crumb, missing title, path without expected prefix, Windows backslash paths |
| `TestParseMarkdownFile` | 17 | Version preservation (two versions), title extraction, missing title, `None` title, metadata preservation, no front matter, body cleaning (shortcodes/comments/links), empty body, URL shape (four assertions), `section_path` via full round-trip, no-title round-trip |

### Why parser tests matter

The parser is the first transformation every document passes through. Bugs here
corrupt all downstream artefacts: embeddings, BM25 indices, citations, and
retrieval quality. A wrong URL means a broken citation. A stripped fragment means
a less precise anchor. A mangled path means a wrong section breadcrumb.

Because the parser is a pure text-transformation pipeline, it is also the
easiest layer to test exhaustively with deterministic inputs and outputs. Fixing
bugs is cheaper here than tracing them back from retrieval failures.

### Important technical decisions

**Version not embedded in URLs.** The kubernetes.io website does not encode
version in canonical doc paths — versioned content is served by different
subdomains or via the Hugo version selector. Embedding a version in the URL
would generate links that do not exist. The design stores `version` on
`ParsedDocument` and leaves URL-to-version mapping to the retrieval layer, which
has the full context needed to construct versioned links if required.

**`pathlib.Path.as_posix()` for cross-platform normalisation.** Using
`Path(p).as_posix()` is idiomatic Python for converting OS-specific separators
to forward slashes before string operations. It is cheaper and more correct than
`.replace("\\", "/")` because it handles mixed separators and UNC paths.

**`str.removesuffix()` over conditional slice.** Python 3.9+ `removesuffix` is
both clearer in intent and what Ruff's FURB188 rule enforces. It eliminates the
risk of accidentally removing characters when the string does not end with the
suffix.

**`pytest.tmp_path` fixture for file round-trip tests.** `tmp_path` is pytest's
built-in isolated temporary directory. It is automatically cleaned up and avoids
any interaction with the working tree. Files are written at paths that mirror the
real `content/en/docs/` structure so URL and section-path logic is exercised
realistically.

### Validation commands

```bash
# Run all tests
python -m pytest -v

# Lint check
python -m ruff check .

# Auto-fix lint issues (used during development)
python -m ruff check . --fix

# Dependency integrity
python -m pip check
```

**Results:**
- `pytest`: 55 passed (54 parser tests + 1 smoke test)
- `ruff check`: All checks passed
- `pip check`: No broken requirements found
