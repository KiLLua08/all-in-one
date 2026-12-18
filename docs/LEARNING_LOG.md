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

---

## Phase 3: Versioned Kubernetes Documentation Downloader

**Built:**
- `src/all_in_one/ingestion/version_map.py` — verified branch mapping
- `src/all_in_one/ingestion/downloader.py` — HTTP-based downloader with CLI
- `tests/test_downloader.py` — 42 tests, fully offline (all network mocked)

### Where the data comes from

Source repository: **https://github.com/kubernetes/website**

The kubernetes/website repository contains the Hugo source for the Kubernetes
documentation website. English documentation lives under `content/en/docs/`.

Each supported documentation version maps to a **`dev-{major}.{minor}` branch**
on that repository. This mapping was verified by confirming that
`content/en/docs/` with its expected subdirectories (`concepts`, `tasks`,
`tutorials`, `reference`, `setup`) exists on each branch via the GitHub
Contents API.

### How version mapping works

Kubernetes release tags (e.g. `v1.29.0`) on the kubernetes/website repo
correspond to website build/deployment snapshots, **not** to documentation
content versions. The correct references are the `dev-` branches:

| Version label | Branch        | Verification status |
|---------------|---------------|---------------------|
| `v1.29`       | `dev-1.29`    | Confirmed ✓         |
| `v1.30`       | `dev-1.30`    | Confirmed ✓         |
| `v1.31`       | `dev-1.31`    | Confirmed ✓         |

Verification was done on 2025-07-20 using:
```
GET https://api.github.com/repos/kubernetes/website/contents/content/en/docs?ref=dev-1.29
```
Which returned a directory listing including `concepts/`, `tasks/`, `tutorials/`,
`reference/`, and `setup/`.

To add a new version, confirm the branch exists on GitHub, check that
`content/en/docs/` is present, and add the entry to `version_map.py`.

### Downloader architecture

The downloader avoids cloning the entire repository (>1 GB) by using three
GitHub API endpoints:

1. **Git Trees API (top-level, non-recursive)** — walks `branch root → content
   → en → docs` to retrieve the tree SHA for `content/en/docs/`.
2. **Git Trees API (recursive)** — fetches the full recursive file listing for
   the docs subtree in a single request.
3. **raw.githubusercontent.com** — downloads each `.md` file individually.

This approach requires no Git tooling, works on Windows and Linux, and downloads
only Markdown files (images and other assets are skipped).

Retry logic: up to 3 retries with exponential back-off on HTTP 429/503 and
transient network errors. Non-retryable HTTP errors (e.g. 404) are raised
immediately. A single-file download failure is logged and skipped rather than
aborting the entire version.

### How to download documentation (Windows PowerShell)

```powershell
# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# Download v1.29 and v1.30 into the default data directory
python -m all_in_one.ingestion.downloader --versions v1.29 v1.30

# Download with a custom output directory
python -m all_in_one.ingestion.downloader --versions v1.29 --output data\raw\kubernetes

# Force redownload even if files already exist
python -m all_in_one.ingestion.downloader --versions v1.29 --force

# Download with verbose debug logging
python -m all_in_one.ingestion.downloader --versions v1.29 --log-level DEBUG
```

### Where downloaded files are stored

```
data/
└── raw/
    └── kubernetes/
        ├── v1.29/
        │   ├── _index.md
        │   ├── concepts/
        │   │   ├── architecture/
        │   │   │   └── nodes.md
        │   │   └── workloads/
        │   │       └── pods.md
        │   ├── tasks/
        │   └── tutorials/
        └── v1.30/
            └── ...
```

The directory structure mirrors `content/en/docs/` from the kubernetes/website
repository. Files for different versions are kept in separate subdirectories and
are never mixed.

### Why datasets are not committed to Git

The raw Kubernetes documentation across three versions amounts to several
thousand Markdown files and multiple megabytes of text. Committing large data
files to Git:

- Bloats the repository for every clone and checkout.
- Makes it harder to update (a data change forces a full re-clone on CI).
- Is incompatible with the upcoming DVC (Data Version Control) phase of the
  project, which will manage data artifacts in a dedicated remote store.

The `data/` directory is already listed in `.gitignore`. Future phases will use
DVC to track data provenance and enable reproducible downloads without
committing the files themselves.

### How the downloader connects to the parser

The file path written by the downloader (e.g.
`data/raw/kubernetes/v1.29/concepts/workloads/pods.md`) can be passed directly
to `parse_markdown_file`:

```python
from all_in_one.ingestion.parser import parse_markdown_file

doc = parse_markdown_file(
    "data/raw/kubernetes/v1.29/concepts/workloads/pods.md",
    version="v1.29",
)
print(doc.title)        # e.g. "Pods"
print(doc.url)          # https://kubernetes.io/docs/concepts/workloads/pods
print(doc.section_path) # Concepts > Workloads > Pods
```

The parser's `_build_url` function locates the `content/en/docs/` segment in the
path to generate the correct URL. Because the downloaded files are stored at
`data/raw/kubernetes/{version}/`, the path does **not** contain
`content/en/docs/` and the parser falls back to using the full path after
`data/raw/kubernetes/{version}/` as the URL suffix. A future integration step
should either: (a) pass the relative path directly to the parser, or (b) adjust
`_build_url` to also handle `data/raw/kubernetes/{version}/` as a known prefix.
This is documented as a known limitation.

### Important technical decisions

**GitHub Git Trees API over `git clone --filter=blob:none`.** A sparse/partial
clone requires Git 2.27+ and complicates cross-platform setup. The Trees API
approach requires only Python's standard library (`urllib.request`, `json`) and
no external binaries.

**Only `.md` files are downloaded.** Images (`*.png`, `*.svg`), YAML
configuration, and other assets are excluded. The parser only consumes Markdown,
and downloading non-text assets would add significant download time and storage
for no retrieval benefit.

**`data/` is already in `.gitignore`.** No `.gitignore` changes were needed.
The existing entry was confirmed to cover `data/raw/kubernetes/`.

**`version_map.py` as the single source of truth.** Both the downloader and
tests import from `version_map.py`. Adding a new version requires only a
one-line addition there; no other files need changing.

**Tests are fully offline.** All `urlopen` calls are intercepted with
`unittest.mock.patch`. This keeps CI fast (< 3 seconds for 42 tests) and
independent of GitHub API availability or rate limits.

### Validation commands

```powershell
# Full test suite (97 tests)
python -m pytest -v

# Lint
python -m ruff check .

# Dependency integrity
python -m pip check
```

**Results:**
- `pytest`: 97 passed (42 downloader + 54 parser + 1 smoke)
- `ruff check`: All checks passed
- `pip check`: No broken requirements found

---

## Phase 2.1: Downloader–Parser Integration Fixes

**Built:** Corrections to parser/downloader integration, failure reporting,
tree truncation handling, and version verification.

Files changed:
- `src/all_in_one/ingestion/parser.py` — dual-layout path recognition,
  `source_rel_path` field, `parse_downloaded_file()` convenience function
- `src/all_in_one/ingestion/downloader.py` — `DownloadResult` dataclass,
  atomic writes, truncation hard error
- `src/all_in_one/ingestion/version_map.py` — full verification evidence for
  all three versions
- `tests/test_parser.py` — expanded to 109 tests covering both path layouts,
  `_decompose_path`, `_build_url`, `parse_downloaded_file`
- `tests/test_downloader.py` — expanded to 55 tests covering `DownloadResult`,
  truncation raising, atomic write cleanup, CLI exit codes

### Problem 1: Parser/downloader path incompatibility — fixed

The downloader stores files at `data/raw/kubernetes/{version}/{rel}`.
The parser previously only recognised `content/en/docs/` paths, so downloaded
files would get URLs containing the full storage path rather than the canonical
`https://kubernetes.io/docs/{rel}` URL.

**Fix:** Added `_decompose_path(path)` which normalises OS path separators,
then checks for two recognised prefixes in order:

1. `content/en/docs/` → strips prefix, returns `(rel_path, None)`
2. `data/raw/kubernetes/` → strips prefix, extracts version segment and
   `rel_path`, returns `(rel_path, version)`

Both `_build_url` and `_build_section_path` now delegate to `_decompose_path`
so they produce identical output for both layouts.

A new `source_rel_path` field on `ParsedDocument` exposes the doc-relative path
(e.g. `concepts/workloads/pods.md`) independently of the storage layout.

A new `parse_downloaded_file(path)` function extracts the version from the path
automatically and raises `ValueError` when the path is not a downloaded-dataset
path.

Verified in tests:
- `test_source_and_downloaded_paths_produce_same_url`
- `test_downloaded_path_url_correct`
- `test_section_path_via_round_trip_downloaded`
- Windows backslash variants of all path tests

### Problem 2: Download failures not reported as errors — fixed

Previously `download_version` returned `(downloaded, skipped)` and silently
swallowed individual file failures (logging them but not propagating the signal
to the CLI, which could exit 0 even after files failed).

**Fix:** Replaced the `(int, int)` return type with `DownloadResult`, a
dataclass that tracks `downloaded`, `skipped`, `failed`, `failed_paths` (a list
of `(path, reason)` pairs), and a `complete` property.  `download_version` calls
`result.record_failure(rel_path, reason)` for each HTTP or network error; the
result is returned with `complete = False` when any file failed.

The CLI checks `result.complete` and sets `any_failure = True` when it is
`False`, returning exit code 1.

Atomic write: files are written to `{dest}.tmp` first, then renamed into place.
If the download raises, the `.tmp` file is unlinked.  An existing cached file
is never corrupted by a failed force-redownload.

### Problem 3: Version mapping verification — updated

All three versions were confirmed against the GitHub Contents API on 2025-07-20:

| Version | Branch    | Branch SHA (prefix)  | Witness .md files              |
|---------|-----------|----------------------|--------------------------------|
| v1.29   | dev-1.29  | 568279084afc…        | _index.md (90B), test.md (10728B) |
| v1.30   | dev-1.30  | 344254b07fa2…        | _index.md (90B), test.md (10728B) |
| v1.31   | dev-1.31  | b1972bd5a3c3…        | _index.md (90B), test.md (10917B) |

Each branch has `concepts`, `tasks`, `tutorials`, `reference`, `setup` as
top-level subdirectories under `content/en/docs/`.  All entries in
`version_map.py` are verified.

### Problem 4: Tree truncation — fixed

Previously `_list_markdown_files` warned on a truncated GitHub tree response
and continued, potentially producing an incomplete download with no error
signal.

**Fix:** Truncation now raises `ValueError` immediately with an actionable
error message that names the SHA and suggests how to resolve it (fetch sub-trees
individually or use sparse-checkout).  `download_version` propagates this
exception so the CLI reports a failure.  Tests verify both the raise and the
error message content.

### Validation commands

```powershell
# Full test suite (165 tests)
python -m pytest -v

# Lint
python -m ruff check .

# Dependency integrity
python -m pip check
```

**Results:**
- `pytest`: 165 passed (55 downloader + 109 parser + 1 smoke)
- `ruff check`: All checks passed
- `pip check`: No broken requirements found

---

## Phase 3.1: Parser Shortcode Preservation

**Built:** Selective Hugo shortcode handling in
`src/all_in_one/ingestion/parser.py` plus 23 regression tests in
`tests/test_parser.py`.

Previously `clean_body()` stripped **every** Hugo shortcode, silently
discarding real content: glossary term text, section headings, and code
sample references.

### What changed

- **Delimiter-aware shortcode regex.** `{{< ... >}}` and `{{% ... %}}` are now
  matched as pairs, and Hugo comment shortcodes (`{{%/* ... */%}}`) are
  recognised and removed whole.
- **`glossary_tooltip`** now emits its `text` attribute (falling back to
  `term_id`), preserving the visible glossary term inline.
- **`heading`** shortcode identifiers (`objectives`, `prerequisites`,
  `whatsnext`, `cleanup`, `seealso`, `synopsis`, `options`, `envvars`) map to
  readable headings via `_HEADING_ID_MAP`; unknown ids fall back to title case.
- **`code`, `code_sample`, and `codenew`** shortcodes always preserve the
  `file` reference. `_resolve_code_file` attempts local resolution relative to
  the document, `examples/` beside it, `content/en/examples/`, and the
  downloaded dataset's `examples/` directory; resolved files are inlined as
  fenced code blocks with language from the `language` attribute or file
  extension. Unresolved references become an explicit placeholder containing
  the original filename.
- `clean_body(text, doc_path=None)` and `strip_hugo_shortcodes(text,
  doc_path=None)` gained optional parameters; existing call signatures remain
  valid.

### Validation

- `pytest`: 193 passed
- `ruff check`: All checks passed
- `pip check`: No broken requirements found

---

## Phase 4: Versioned Document Chunking and Processing

**Built:**
- `src/all_in_one/ingestion/chunker.py` — deterministic, pure chunking logic
- `src/all_in_one/ingestion/processor.py` — versioned filesystem walk,
  exclusions, version validation, JSONL + manifest output, CLI
- `tests/test_chunker.py` (22 tests) and `tests/test_processor.py` (31 tests)

### Chunking design

- `chunk_document(doc, chunk_size=2500, overlap=300)` is a pure function of a
  `ParsedDocument` — no I/O — so it is fully unit-testable.
- The body is decomposed into blocks at blank-line boundaries; fenced code
  blocks are always atomic. H2–H4 headings delimit sections; a heading stack
  produces `heading_path` and a Hugo-style `anchor` (explicit `{#anchor}`
  suffixes are honoured, generated slugs are deduplicated).
- Oversized sections are packed greedily at block boundaries; the next chunk
  is seeded with trailing blocks totalling ≤ `overlap` chars. Non-code blocks
  larger than `chunk_size` (e.g. long tables) are split at line boundaries;
  a single atomic block larger than the target becomes its own chunk.
- Adjacent chunks are merged when their combined length fits `chunk_size` and
  at least one is small (< `chunk_size // 4`), collapsing tiny sections while
  keeping the earlier chunk's heading metadata.
- IDs: `doc_id`/`chunk_id` are SHA-256 derived and deterministic;
  `content_hash` covers only chunk text so identical content hashes identically
  across Kubernetes versions.

### Processor design

- Explicit, documented exclusions: root `test.md`, top-level `contribute/`,
  `doc-contributor-tools/`, `home/`. All of `reference/` is kept.
- Version isolation: the path-encoded version must equal the requested
  version; the parsed document's version is verified again. Mismatches raise
  rather than defaulting.
- Outputs per version: `chunks.jsonl` (sorted keys, `ensure_ascii=False`,
  `\n` newlines — byte-deterministic) and `manifest.json` with document/chunk
  counts, chunking settings, and the DVC `.dir` md5 when
  `data/raw/kubernetes.dvc` is present.
- CLI: `python -m all_in_one.ingestion.processor --versions v1.29 v1.30`.

### Housekeeping

- `data/processed/` added to `.gitignore`; processed output is regenerable and
  intentionally not DVC-tracked yet.

### Validation

```powershell
python -m pytest -v
python -m ruff check .
python -m pip check
python -m all_in_one.ingestion.processor --versions v1.29 v1.30
```

**Results:**
- `pytest`: 246 passed (22 chunker + 31 processor + existing suite)
- `ruff check`: All checks passed
- `pip check`: No broken requirements found
- Processor run: v1.29 → 859 docs / 4495 chunks; v1.30 → 1299 docs / 5531 chunks
- Repeatability: two consecutive runs produced byte-identical `chunks.jsonl`
  and `manifest.json` (SHA-256 verified)

---

## Phase 4.1: Citation-Safe Chunk Merging

**Fixed:** `_merge_tiny()` in `src/all_in_one/ingestion/chunker.py` could merge
adjacent chunks from *different* heading sections while keeping only the
earlier chunk's `heading_path` and `anchor`.

### Why this matters

`citation_url`, `heading_path`, and `anchor` are the provenance fields a
retrieval layer uses to cite sources. When a chunk containing content from a
later heading (e.g. `## Beta`) was merged into an earlier chunk (e.g. under
`## Alpha`), every citation for that content would point at the wrong section —
silently corrupting answers. Chunk text and citation metadata must always
describe the same content.

### Fix

`_merge_tiny()` now requires `heading_path` **and** `anchor` to be identical
before merging, in addition to the existing size checks. Tiny pieces from the
same section (or heading-less preamble chunks) still merge; chunks from
different headings always remain separate so each keeps an accurate
`citation_url`.

Processed datasets were not regenerated; the fix only changes merge decisions
for future runs.

---

## Phase 5.1: Indexing Configuration and Chunk Validation

**Added:** `src/all_in_one/indexing/config.py` and
`src/all_in_one/indexing/chunks.py` — the foundation for embedding generation
and Qdrant indexing (Task 5, approved architecture).

### Concepts introduced

- **`IndexConfig`** — frozen dataclass holding the agreed indexing settings:
  `BAAI/bge-small-en-v1.5` (384-dim), cosine distance, `k8s_docs` collection,
  embedded local Qdrant at `data/index/qdrant`, batch size 64, device
  `auto|cpu|cuda`. `__post_init__` validates values; `from_env()` reads
  `INDEX_*` environment overrides. The model name + dimensions are part of the
  config so an incompatible model can never silently reuse an existing index.
- **Fail-fast JSONL validation** — `iter_chunk_records()` lazily yields
  validated chunk dicts; `load_chunks()` collects them. Every record must match
  the 15-field `Chunk` schema (13 `str` fields + `chunk_index`/`char_count`
  ints; `bool` rejected as int). Errors are `ChunkValidationError` (a
  `ValueError`) carrying `path:line` — malformed JSON, missing fields, wrong
  types, and duplicate `chunk_id`s are never silently skipped. Missing files
  raise `FileNotFoundError`; empty files yield an empty list.

### Design decisions

- Plain dataclass + env parsing instead of pydantic-settings: no new
  dependencies, and the config surface is small enough to validate by hand.
- Validation lives in `indexing/` (not `ingestion/`) because it guards the
  *consumer* contract — the producer (`chunker.py`) is unchanged.
- Tests are fully offline: synthetic JSONL via `tmp_path`, no model or
  Qdrant needed in this phase.

---

## Phase 5.2: Embedding Engine

**Added:** `src/all_in_one/indexing/embedder.py` — the embedding layer for
Task 5, plus bool/type hardening in `IndexConfig`.

### Concepts introduced

- **`Embedder` protocol** — `dimensions` property + `embed(texts)` method, so
  the future indexer is decoupled from any specific backend.
- **Lazy model loading** — `SentenceTransformerEmbedder` does not touch
  `sentence-transformers`/`torch` at import or construction time; weights load
  on the first `embed()` call via an injectable `model_loader`, which keeps
  the test suite fully offline.
- **Device resolution** — `auto` probes `torch.cuda.is_available()` (also
  injectable as `cuda_check`) and falls back to CPU; explicit `cuda` raises
  `EmbeddingError` when unavailable rather than silently degrading.
- **Batched, normalized output** — texts are sliced into
  `config.batch_size` chunks; `encode()` runs with
  `normalize_embeddings=True, convert_to_numpy=True`; results are validated
  for shape `(n_texts, config.embedding_dimensions)` and finiteness before
  being returned as plain Python floats.
- **BGE asymmetry note** — document texts are embedded *without* the BGE query
  instruction prefix; that prefix belongs to the future retrieval/query path.
- **Config hardening** — `IndexConfig` now raises `TypeError` for non-int
  (including `bool`) values of `embedding_dimensions`/`batch_size`, closing a
  Phase 1 hole where `True`/`False` passed the `<= 0` check.

### Design decisions

- Model name and dimensions come only from `IndexConfig`; the embedder never
  substitutes a different model, and a dimension mismatch is a hard error.
- `sentence-transformers` is imported inside the default loader so importing
  `all_in_one.indexing.embedder` stays cheap.
- Optional real-model smoke test gated behind `RUN_MODEL_TESTS=1` (skipped by
  default; uses the locally cached `BAAI/bge-small-en-v1.5` weights).

### Phase 5.2 follow-up: normalized embedding errors

`SentenceTransformerEmbedder.embed()` now validates **each batch** before
concatenation: `model.encode()` exceptions, array-conversion failures, and
shape mismatches are wrapped in `EmbeddingError` naming the batch number
(`batch N/M`) and model; an existing `EmbeddingError` propagates unchanged.

---

## Phase 5.3: Qdrant Vector Storage

**Added:** `src/all_in_one/indexing/store.py` — persistent embedded local
Qdrant (`QdrantClient(path=...)`) for chunk vectors and payloads.

### Concepts introduced

- **Deterministic point IDs** — `uuid5(NAMESPACE_URL, chunk_id)` makes upserts
  idempotent by construction: re-indexing the same chunk replaces its point.
- **Sidecar index manifest** — Qdrant records vector size/distance but not the
  embedding model, so `index_manifest.json` (sibling of the Qdrant dir,
  written atomically via temp-file + `os.replace`) stores model name,
  dimensions, distance, and collection name. `ensure_collection()` validates
  both the live collection params and the manifest; a collection without a
  manifest is refused (`CollectionCompatibilityError`) rather than adopted.
- **Explicit stale cleanup** — `delete_stale(version, keep_ids)` scrolls only
  points with `payload.version == version` and deletes IDs whose `chunk_id`
  left the keep set, in paginated batches. It is never called by
  `upsert_points`; the indexer invokes it only after all batches succeed.
  Failure guarantee: if a later upsert batch fails, earlier batches remain —
  the index may be partially updated, but no points are deleted
  automatically; re-upserting alone does not remove stale points — a
  complete run followed by explicit `delete_stale` reconciles the index.
  An empty keep set requires
  `allow_empty=True` to prevent wiping a whole version.
- **Local-mode caveat** — embedded Qdrant accepts but ignores payload
  indexes; the `version` payload index is still created for future
  server-mode use, and version filtering works correctly without it.

---

## Phase 5.4: Indexing Pipeline and CLI

**Added:** `src/all_in_one/indexing/indexer.py` — `index_version()` +
`IndexResult` + CLI (`python -m all_in_one.indexing.indexer --versions ...`).

### Concepts introduced

- **Streaming batch pipeline** — `iter_chunk_records()` feeds records in
  `config.batch_size` chunks; each batch is version-checked, embedded,
  point-built, and upserted before the next is read. Only one batch of
  texts/vectors/points plus the `expected_ids` set is held in memory.
- **Version isolation** — every record's `version` must equal the requested
  label (`ValueError` otherwise); nothing is skipped or relabeled.
- **Failure safety** — `delete_stale()` runs only after the whole input is
  consumed and all batches upserted. Embed/vector-count/point/upsert
  failures are wrapped in `IndexingError` (original as `__cause__`) and
  propagate without cleanup. Empty input raises unless `allow_empty=True`,
  which then clears only that version via `delete_stale(version, set(),
  allow_empty=True)`.
- **Shared resources** — the CLI builds one `SentenceTransformerEmbedder` and
  one `QdrantStore` for all requested versions (model loads at most once) and
  closes the store in `finally`.
- **Qdrant local-mode normalization** — embedded Qdrant L2-normalizes vectors
  at storage time (verified: `[3,4,0,0]` is stored as `[0.6,0.8,0,0]`).
  Harmless here because `bge-small` embeddings are already unit-normalized,
  but tests must use unit-norm fake vectors to observe pairing.

---

## Phase 6.1: Dense Retrieval Engine

**Added:** `src/all_in_one/retrieval/retriever.py` — `Retriever`,
`RetrievalResult`, `RetrievalError`, plus small read-side additions to
`QdrantStore` (`collection_exists()`, `search()`).

### Concepts introduced

- **Dense retrieval** — a query is embedded into the same 384-dim vector
  space as the indexed chunks and Qdrant returns the nearest neighbors by
  cosine similarity.
- **Cosine similarity** — dot product of L2-normalized vectors; scores in
  `[-1, 1]`, higher = more similar. Both indexed docs and queries are
  unit-normalized, so inner product == cosine.
- **Query vs document embeddings** — asymmetric embedding: documents are
  indexed as plain text, but BGE models expect queries prefixed with
  `"Represent this sentence for searching relevant passages: "`. The prefix
  is applied only to the query inside `Retriever.search()` and only when the
  configured model name contains "bge".
- **In-database version filtering** — `version` becomes a Qdrant
  `query_filter` (`payload.version == v`), so other versions are never
  retrieved, scored, or post-filtered. Invalid labels reuse the indexer's
  strict `vMAJOR.MINOR` ASCII regex.
- **Validation discipline** — query must be non-empty, `top_k` a positive
  int (bool rejected), version strictly formatted, collection must exist,
  and the returned query vector must match configured dimensions. Failures
  raise `RetrievalError`/`ValueError` — never silent fallbacks or model swaps.

### Design decisions

- `QdrantStore.search()` added rather than a second client: encapsulates
  vector validation, version filter construction, and `query_points`.
- No new collection, no index mutation, embedder injected (same instance
  pattern as the indexer; model loads lazily once).
- CLI `python -m all_in_one.retrieval.retriever --query ... --version ... --top-k N`
  for manual smoke tests against the real index.

### Phase 6.1 review fixes

- **Read-only compatibility validation** — `Retriever.search()` now calls
  `QdrantStore.validate_collection_compatibility()` before embedding.  It
  checks collection existence, manifest readability/validity, manifest↔config
  agreement (model, dimensions, distance, collection name), and live
  collection vector config — all without creating, writing, or mutating
  anything.  Manifest compatibility matters because Qdrant itself records
  only vector size/distance, not the embedding model: without the sidecar
  manifest, a collection built with a different model is indistinguishable
  and queries would silently return garbage.
- **Strict payload validation** — `_result_from_payload()` now requires all
  11 citation-relevant fields as strings and raises `RetrievalError` naming
  the missing/invalid fields, instead of substituting `""`.  A chunk without
  a `citation_url` is worse than no chunk: it would produce an answer with
  broken provenance.
- **Shared version validation** — the strict ASCII `v[0-9]+\.[0-9]+` label
  check moved to `ingestion/version_map.validate_version_label()`, used by
  both indexer and retriever.  One definition means the accepted format can
  never drift between write and read paths, and retrieval no longer imports
  a private name from the indexer.
- **Resource management** — `SentenceTransformerEmbedder.close()` releases
  the lazily loaded model; the retriever CLI closes embedder and store in
  nested `finally` blocks so both are released on success and failure.
- Tests: vacuous `or True` top_k assertion replaced with a real default-limit
  test; sparse-payload test rewritten to expect `RetrievalError`.

---

## Phase 6.2: BM25 Keyword Retrieval

**Added:** `src/all_in_one/retrieval/bm25_retriever.py` — `BM25Retriever`,
`BM25RetrievalResult`, `BM25RetrievalError`, plus CLI
`python -m all_in_one.retrieval.bm25_retriever`.

### Concepts introduced

- **BM25 (Okapi)** — a lexical ranking function scoring documents by
  weighted term frequency and inverse document frequency.  It measures
  *word overlap*, not meaning: "NodePort" matches "nodeport" literally,
  while a synonym like "expose" only helps if the doc uses it.
- **Tokenization** — lowercase + `[a-z0-9]+` runs; punctuation splits,
  no stemming or stopword removal.  Deliberately simple so ranking is
  explainable.
- **Dense vs lexical retrieval** — dense retrieval (Phase 6.1) embeds the
  query and finds semantically similar vectors; BM25 finds documents
  containing the query's terms.  They fail differently: dense can miss
  exact identifiers, BM25 can miss paraphrases.  They are kept independent
  — hybrid fusion is a later task.
- **Version filtering** — the corpus is loaded per version directory;
  each document's version is recorded at index build time and a boolean
  mask restricts candidates, so other versions are never returned.
- **Candidate vs score** — `BM25Okapi` floors *negative* idf at
  `epsilon * average_idf` (verified in rank-bm25 0.2.2 source), but idf
  can still be exactly zero, so a genuine match may score 0.0.  A chunk
  is therefore a candidate iff it shares ≥1 query token; candidates rank
  by score.  An all-empty-token corpus is rejected at build time because
  `avgdl` would be 0 and the idf average would divide by zero.
- **Corpus reuse** — `BM25Okapi` is built once per `BM25Retriever` and
  reused across queries; records are re-validated by
  `indexing.chunks.iter_chunk_records` (no schema duplication).

### CLI

    python -m all_in_one.retrieval.bm25_retriever \
        --query "How do I configure a NodePort service?" \
        --version v1.29 --top-k 5

### Limitations

- No stemming: "running"/"run" are different terms; no synonyms.
- Hyphenated terms split (`kube-apiserver` → `kube`, `apiserver`).
- Common terms have weak or zero idf (negative idf is floored at
  `epsilon * average_idf`, and idf can be exactly zero) — keyword noise
  is possible.
- Corpus held fully in memory (~10k chunks — fine on CPU).

---

## Phase 6.3: Hybrid Retrieval (RRF)

**Added:** `src/all_in_one/retrieval/hybrid_retriever.py` —
`HybridRetriever`, `HybridRetrievalResult`, `HybridRetrievalError`.

### Concepts introduced

- **Dense vs BM25 retrieval** — dense retrieval (Phase 6.1) ranks by
  semantic vector similarity; BM25 (Phase 6.2) ranks by literal term
  overlap.  They fail differently: dense can miss exact identifiers,
  BM25 can miss paraphrases.
- **Why raw scores are never added** — dense scores are cosine
  similarities bounded in `[-1, 1]`; BM25 scores are unbounded,
  corpus-dependent term weights.  Their scales are incomparable, so a
  weighted sum would be dominated by whichever scale is larger.
- **Reciprocal Rank Fusion (RRF)** — fuses *rankings*, not scores.  Each
  retriever contributes `1 / (rrf_k + rank)` for every chunk it
  returned, summed across retrievers.  Default `rrf_k = 60` (the value
  from the original RRF paper).  A chunk found by both retrievers gets
  two contributions; a chunk found by one gets one.
- **1-based ranks** — ranks are positions in each retriever's returned
  list starting at 1, so the best hit contributes `1/(k+1)`, the second
  `1/(k+2)`, etc.  RRF is defined over ranks, not scores; this is the
  standard convention.  Zero-based ranks would instead give the top hit
  `1/k` rather than `1/(k+1)`, changing the weighting.
- **Deduplication by `chunk_id`** — the same chunk appearing in both
  lists contributes once with both ranks recorded.  If the two results
  disagree on any metadata field, `HybridRetrievalError` is raised
  rather than silently picking one.
- **Explainability** — each fused result preserves the original
  `dense_score`/`bm25_score` untouched plus `dense_rank`/`bm25_rank`
  (or `None` when absent), alongside the combined `rrf_score`.

### Numerical example (rrf_k = 60)

Chunk X ranked #1 by dense and #3 by BM25:
`rrf = 1/(60+1) + 1/(60+3) = 0.01639 + 0.01587 = 0.03226`.
Chunk Y ranked #1 by dense only: `rrf = 1/61 = 0.01639` — appearing in
both lists roughly doubles a top-ranked chunk's fused score.

### Limitations

- RRF can only rerank what the component retrievers returned: a
  relevant chunk missing from *both* candidate lists cannot be
  recovered.
- Fusion quality depends on each retriever's `top_k`: a chunk ranked
  #6 by BM25 is invisible if BM25 was only asked for 5.
- Ties are broken deterministically by `chunk_id` ascending.
