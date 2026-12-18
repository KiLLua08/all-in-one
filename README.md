# all-in-one

Versioned Technical Documentation Assistant for Kubernetes. This project enables users to query specific versions of Kubernetes documentation, compare differences between releases, and troubleshoot issues with accurate citations.

## Architecture

```mermaid
graph TD
    A[Data Ingestion] --> B[Hybrid Indexing]
    B --> C[Qdrant / BM25]
    D[User Query] --> E[LangGraph Agent]
    E --> F[Version Router]
    F --> G[Hybrid Retriever]
    G --> H[Reranker]
    H --> I[LLM Generator]
    I --> J[Response with Citations]
    
    subgraph MLOps
        K[MLflow Tracking]
        L[RAGAS Evaluation]
    end
```

## Roadmap

- [x] **Phase 1: Setup** - Repository structure, CI, and roadmap.
- [x] **Phase 2: Data Ingestion** - Versioned k8s docs scraping and processing.
- [ ] **Phase 3: Retrieval Baseline** - Hybrid search (BGE + BM25) in Qdrant.
- [ ] **Phase 4: Evaluation Set** - Benchmarking suite with 50+ golden questions.
- [ ] **Phase 5: Agent Development** - LangGraph orchestration and version routing.
- [ ] **Phase 6: MCP + UI** - Desktop integration and Streamlit interface.
- [ ] **Phase 7: Fine-tuning** - Reranker optimization with hard negatives.
- [ ] **Phase 8: MLOps Polish** - CI/CD, DVC, and automated testing.
- [ ] **Phase 9: Final Report** - Documentation and project presentation.

## Setup

1. `python -m venv .venv`
2. `source .venv/bin/activate` (or `.venv\Scripts\activate` on Windows)
3. `pip install -e ".[dev]"`

## Downloading Kubernetes Documentation

Documentation is fetched from [kubernetes/website](https://github.com/kubernetes/website) using the official `dev-{major}.{minor}` branches (e.g. `dev-1.29`). No Git tooling is required — the downloader uses the GitHub API and raw content URLs.

```powershell
# Download v1.29 and v1.30
python -m all_in_one.ingestion.downloader --versions v1.29 v1.30

# Force redownload of existing files
python -m all_in_one.ingestion.downloader --versions v1.29 --force

# Custom output directory
python -m all_in_one.ingestion.downloader --versions v1.29 --output data\raw\kubernetes
```

Files are saved under `data/raw/kubernetes/{version}/` preserving the original directory hierarchy. The `data/` directory is excluded from Git (see `.gitignore`); a future DVC phase will manage data provenance.

Supported versions: **v1.29**, **v1.30**, **v1.31** — all verified against `github.com/kubernetes/website` on 2025-07-20. See `src/all_in_one/ingestion/version_map.py` to add more.

The CLI exits with code **1** if any file fails to download after retries. A partial download preserves already-fetched files; re-running without `--force` will only retry failed files.

## Parsing Downloaded Documentation

Downloaded files can be passed directly to the parser. Both the source-tree layout (`content/en/docs/…`) and the downloaded-dataset layout (`data/raw/kubernetes/{version}/…`) are recognised; both produce identical canonical URLs.

```python
from all_in_one.ingestion.parser import parse_markdown_file, parse_downloaded_file

# Using an explicit version
doc = parse_markdown_file("data/raw/kubernetes/v1.29/concepts/workloads/pods.md", "v1.29")
print(doc.url)          # https://kubernetes.io/docs/concepts/workloads/pods
print(doc.section_path) # Concepts > Workloads > Pods
print(doc.source_rel_path)  # concepts/workloads/pods.md

# Version extracted automatically from path
doc = parse_downloaded_file("data/raw/kubernetes/v1.29/concepts/workloads/pods.md")
print(doc.version)      # v1.29
```

## Processing and Chunking

Downloaded Markdown is chunked into versioned JSONL for retrieval. The processor
walks `data/raw/kubernetes/{version}/`, applies narrow exclusion rules, validates
that each file's path-encoded version matches the requested version, and writes:

```
data/processed/kubernetes/{version}/chunks.jsonl   # one chunk per line
 data/processed/kubernetes/{version}/manifest.json  # counts + settings + DVC hash
```

```powershell
python -m all_in_one.ingestion.processor --versions v1.29 v1.30

# Custom chunking parameters and locations
python -m all_in_one.ingestion.processor --versions v1.29 `
    --input-root data\raw\kubernetes `
    --output-root data\processed\kubernetes `
    --chunk-size 2500 --overlap 300
```

Chunking splits on H2–H4 heading hierarchy first, keeps code fences atomic, and
breaks oversized sections at paragraph boundaries. Each chunk carries
deterministic `chunk_id`/`doc_id`, `content_hash`, `citation_url` (with heading
anchor), `heading_path`, `section_path`, and provenance fields. Output is
byte-deterministic across runs.

Exclusions are explicit: root `test.md`, and top-level `contribute/`,
`doc-contributor-tools/`, and `home/`. The entire `reference/` tree (including
generated feature-gate and kubectl docs) is kept. Processed output lives under
`data/processed/` which is git-ignored and not yet DVC-tracked.

## Running Tests

```powershell
python -m pytest -v
python -m ruff check .
```
