# VectorLab AI — Interactive HNSW Graph Traversal, Vector Quantization & Filtered Search Studio

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-06b6d4?style=for-the-badge&logo=vercel)](https://vector-index-hnsw-studio-app.vercel.app)
[![FastAPI](https://img.shields.io/badge/FastAPI-Pure_Python-10b981?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![React + TypeScript](https://img.shields.io/badge/React_18-TypeScript_SVG-8b5cf6?style=for-the-badge&logo=react)](https://react.dev)

**VectorLab AI** is a full-stack vector database & approximate nearest neighbor (ANN) systems studio built to visually demonstrate and benchmark the core algorithmic mechanics behind production vector search engines like **Qdrant**:

1. **Multi-Layer HNSW Graph Traversal & Filtered Retrieval Explorer**
   - Real pure-Python implementation of hierarchical multi-layer **HNSW** (`Layer 2` express hubs → `Layer 1` regional highway → `Layer 0` dense proximity graph) over 60 clustered 2D + 32D semantic vectors across 4 domains (`LLM Systems`, `Voice & Audio`, `Computer Vision`, `FinTech & Risk`).
   - Interactive `640×460` SVG graph canvas: click anywhere to relocate query vector **Q**, tune graph degree `M ∈ {4, 8, 12, 16}`, beam width `ef_search ∈ [4, 64]`, and `Top-K`, and watch the exact ordered hop-by-hop descent across layers.
   - Live side-by-side comparison of **Naive Post-Filtering** vs **Filter-Aware HNSW (ACORN / Payload-Index Traversal)**: toggle strict payload filters (`category == "Voice & Audio" AND verified == true`) and observe why naive post-filtering suffers recall starvation (`0%–20%` Recall@5) while filter-aware graph navigation preserves `100%` Recall@5.

2. **Scalar (INT8) & Binary (1-bit) Quantization + Rescoring Lab**
   - Genuine pure-Python vector compression benchmark over 200 L2-normalized 128-dim embeddings comparing **FP32 Exact** (`1.0×` RAM), **INT8 Scalar Quantization** (`4.0×` RAM compression), **1-bit Binary Quantization** via packed integer bitmasks + bitwise Hamming distance (`32.0×` RAM compression), and **BQ + Oversampling & FP32 Rescore** (`2×/4×/8×`).
   - Production cluster RAM & cost calculator (`384d–3072d`, `1M–100M` vectors) plus ready-to-deploy **Qdrant Collection & Search Config JSON**.

3. **`ef_search` × `M` Recall vs Latency Pareto Frontier**
   - Real benchmark sweep across `M ∈ {4, 8, 16}` and `ef_search ∈ {4, 8, 16, 32, 64, 128}` computing measured distance evaluations, exact `Recall@K`, P95 latency, QPS/core, and graph link RAM per 1M vectors.
   - Interactive SVG Pareto frontier chart highlighting non-dominated operating points and recommending the optimal `≥95%` Recall SLA configuration.

## Architecture

```text
vector-index-hnsw-studio-app/
├── api/index.py                  # Vercel serverless entrypoint (FastAPI + static SPA)
├── vercel.json                   # Vercel build & function bundle config
├── requirements.txt              # Pure-Python deps (FastAPI, Pydantic, httpx)
├── backend/
│   ├── app/
│   │   ├── main.py               # FastAPI routes (/api/health, /api/dataset, /api/hnsw/search, ...)
│   │   ├── schemas.py            # Pydantic v2 request/response contracts
│   │   ├── hnsw_engine.py        # Multi-layer HNSW builder, greedy/beam search & ACORN filter traversal
│   │   ├── quant_search.py       # Real FP32, INT8 SQ, 1-bit BQ & Oversampling+Rescore lab
│   │   └── pareto_bench.py       # 240-vector ef_search x M Pareto frontier sweep
│   └── tests/test_vectorlab.py   # 22 pytest verification tests
└── frontend/                     # React 18 + TypeScript + Vite interactive SVG studio
```

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service & engine health check |
| `GET` | `/api/dataset` | 60 clustered vectors, cluster palette, metadata filter options & presets |
| `POST` | `/api/hnsw/search` | Multi-layer HNSW traversal with `none`, `post_filter`, or `filter_aware` mode |
| `POST` | `/api/quantization/benchmark` | Real FP32 / INT8 SQ / 1-bit BQ / BQ+Rescore recall & cluster RAM calculator |
| `POST` | `/api/pareto/sweep` | Real `ef_search × M` Recall@K vs P95 latency Pareto frontier sweep |

## Local Development

```bash
# 1. Run Backend Tests
python3 -m pytest -v backend/tests/test_vectorlab.py

# 2. Start FastAPI Backend
cd backend && uvicorn app.main:app --reload --port 8000

# 3. Start Vite Frontend
cd frontend && npm ci && npm run dev
```

Built by **Krishna Bairagi**.
