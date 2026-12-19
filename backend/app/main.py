"""FastAPI entrypoint for VectorLab AI — HNSW Graph, Vector Quantization & Filtered Search Studio."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.hnsw_engine import build_dataset_response, get_hnsw_index
from app.pareto_bench import run_pareto_sweep
from app.quant_search import run_quantization_benchmark
from app.schemas import (
    DatasetResponse,
    HNSWSearchRequest,
    HNSWSearchResponse,
    ParetoSweepRequest,
    ParetoSweepResponse,
    QuantizationBenchmarkRequest,
    QuantizationBenchmarkResponse,
)

app = FastAPI(
    title="VectorLab AI — HNSW Graph Traversal, Quantization & Filtered Search Studio",
    version="1.0.0",
    description=(
        "Pure-Python multi-layer HNSW graph traversal engine, Scalar (INT8) & Binary (1-bit) "
        "quantization rescoring lab, and Recall/Latency Pareto frontier benchmark."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "app": "VectorLab AI",
        "engine": "pure-python-hnsw-quant-v1",
        "version": "1.0.0",
    }


@app.get("/api/dataset", response_model=DatasetResponse)
def get_dataset() -> DatasetResponse:
    return build_dataset_response()


@app.post("/api/hnsw/search", response_model=HNSWSearchResponse)
def hnsw_search(request: HNSWSearchRequest) -> HNSWSearchResponse:
    index = get_hnsw_index(m=request.m, ef_construction=request.ef_construction)
    return index.search(request)


@app.post("/api/quantization/benchmark", response_model=QuantizationBenchmarkResponse)
def quantization_benchmark(request: QuantizationBenchmarkRequest) -> QuantizationBenchmarkResponse:
    return run_quantization_benchmark(request)


@app.post("/api/pareto/sweep", response_model=ParetoSweepResponse)
def pareto_sweep(request: ParetoSweepRequest) -> ParetoSweepResponse:
    return run_pareto_sweep(request)
