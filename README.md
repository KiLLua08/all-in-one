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

Supported versions: **v1.29**, **v1.30**, **v1.31**. See `src/all_in_one/ingestion/version_map.py` to add more.

## Running Tests

```powershell
python -m pytest -v
python -m ruff check .
```
