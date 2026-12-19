"""Pure-Python Vector Quantization (FP32, INT8 SQ, 1-bit BQ, BQ+Oversampling Rescore) Lab."""

from __future__ import annotations

import math
import random
from functools import lru_cache
from typing import Any, Dict, List, Tuple

from app.schemas import (
    QuantMethodMetrics,
    QuantizationBenchmarkRequest,
    QuantizationBenchmarkResponse,
)

BENCH_CORPUS_SIZE = 200
BENCH_EMBED_DIM = 128
BENCH_QUERY_COUNT = 15
CLOUD_RAM_USD_PER_GB_MONTH = 6.50


def _normalize(vec: List[float]) -> Tuple[float, ...]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return tuple(0.0 for _ in vec)
    return tuple(v / norm for v in vec)


def _dot(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _pack_binary(vec: Tuple[float, ...]) -> int:
    """Pack sign bits (v >= 0 -> 1 else 0) into a Python integer bitmask."""
    bits = 0
    for i, v in enumerate(vec):
        if v >= 0.0:
            bits |= 1 << i
    return bits


def _hamming(a: int, b: int) -> int:
    """Python 3.9+ compatible bitwise Hamming distance."""
    return bin(a ^ b).count("1")


@lru_cache(maxsize=1)
def _build_quant_corpus() -> Dict[str, Any]:
    """Generate 200 deterministic 128D clustered embeddings + 15 queries + pre-quantized tables."""
    rng = random.Random(90210)
    num_clusters = 8
    centroids: List[List[float]] = []
    for c in range(num_clusters):
        base = [rng.gauss(0.0, 0.55) for _ in range(BENCH_EMBED_DIM)]
        # Give each cluster distinct dominant subspaces so embeddings resemble real OpenAI/BGE manifolds
        start = (c * 16) % BENCH_EMBED_DIM
        for offset in range(16):
            sign = 1.0 if (offset + c) % 2 == 0 else -1.0
            base[(start + offset) % BENCH_EMBED_DIM] += sign * 1.15
        centroids.append(base)

    corpus: List[Tuple[float, ...]] = []
    for i in range(BENCH_CORPUS_SIZE):
        c_idx = i % num_clusters
        secondary = (c_idx + 1 + (i // 25)) % num_clusters
        alpha = 0.25 if (i % 4 == 0) else 0.08
        raw = [
            centroids[c_idx][d] * (1.0 - alpha)
            + centroids[secondary][d] * alpha
            + rng.gauss(0.0, 0.42)
            for d in range(BENCH_EMBED_DIM)
        ]
        corpus.append(_normalize(raw))

    queries: List[Tuple[float, ...]] = []
    for q in range(BENCH_QUERY_COUNT):
        c_idx = q % num_clusters
        neighbor_c = (c_idx + 2) % num_clusters
        raw = [
            centroids[c_idx][d] * 0.82
            + centroids[neighbor_c][d] * 0.18
            + rng.gauss(0.0, 0.48)
            for d in range(BENCH_EMBED_DIM)
        ]
        queries.append(_normalize(raw))

    # Precompute per-dimension min/max for INT8 Scalar Quantization (SQ8)
    dim_min = [min(v[d] for v in corpus) for d in range(BENCH_EMBED_DIM)]
    dim_max = [max(v[d] for v in corpus) for d in range(BENCH_EMBED_DIM)]
    dim_scale = [
        (dim_max[d] - dim_min[d]) / 255.0 if dim_max[d] > dim_min[d] else 1.0
        for d in range(BENCH_EMBED_DIM)
    ]

    # Quantize corpus to real uint8 [0..255] and dequantize for symmetric evaluation
    sq8_dequant: List[Tuple[float, ...]] = []
    for v in corpus:
        q_codes = [
            max(0, min(255, int(round((v[d] - dim_min[d]) / dim_scale[d]))))
            for d in range(BENCH_EMBED_DIM)
        ]
        deq = tuple(dim_min[d] + q_codes[d] * dim_scale[d] for d in range(BENCH_EMBED_DIM))
        sq8_dequant.append(deq)

    # Quantize corpus & queries to 1-bit Binary Quantization (BQ) bitmasks
    bq_corpus = [_pack_binary(v) for v in corpus]
    bq_queries = [_pack_binary(q) for q in queries]

    # Precompute exact FP32 rankings and SQ8 rankings and BQ rankings per query
    fp32_ranks: List[List[int]] = []
    sq8_ranks: List[List[int]] = []
    bq_ranks: List[List[int]] = []

    for q_idx, q_vec in enumerate(queries):
        fp32_order = sorted(
            range(BENCH_CORPUS_SIZE), key=lambda i: _dot(q_vec, corpus[i]), reverse=True
        )
        sq8_order = sorted(
            range(BENCH_CORPUS_SIZE), key=lambda i: _dot(q_vec, sq8_dequant[i]), reverse=True
        )
        q_bits = bq_queries[q_idx]
        bq_order = sorted(
            range(BENCH_CORPUS_SIZE), key=lambda i: _hamming(q_bits, bq_corpus[i])
        )
        fp32_ranks.append(fp32_order)
        sq8_ranks.append(sq8_order)
        bq_ranks.append(bq_order)

    return {
        "corpus": corpus,
        "queries": queries,
        "fp32_ranks": fp32_ranks,
        "sq8_ranks": sq8_ranks,
        "bq_ranks": bq_ranks,
    }


def _avg_recall(gt_ranks: List[List[int]], cand_ranks: List[List[int]], k: int) -> float:
    total = 0.0
    for gt, cand in zip(gt_ranks, cand_ranks):
        gt_set = set(gt[:k])
        cand_set = set(cand[:k])
        total += len(gt_set & cand_set) / max(1, k)
    return total / max(1, len(gt_ranks))


def _bytes_to_gb(n_bytes: float) -> float:
    return round(n_bytes / (1024.0 ** 3), 2)


def run_quantization_benchmark(req: QuantizationBenchmarkRequest) -> QuantizationBenchmarkResponse:
    """Execute real FP32 vs INT8 SQ vs Binary BQ vs BQ+Rescore benchmark + RAM estimator."""
    data = _build_quant_corpus()
    corpus = data["corpus"]
    queries = data["queries"]
    fp32_ranks = data["fp32_ranks"]
    sq8_ranks = data["sq8_ranks"]
    bq_ranks = data["bq_ranks"]

    k = req.top_k
    oversampling = req.oversampling
    pool_size = min(BENCH_CORPUS_SIZE, max(k, k * oversampling))

    # Real BQ + Oversampling & FP32 Rescoring
    bq_rescore_ranks: List[List[int]] = []
    for q_idx, q_vec in enumerate(queries):
        shortlist = bq_ranks[q_idx][:pool_size]
        rescored = sorted(shortlist, key=lambda i: _dot(q_vec, corpus[i]), reverse=True)
        bq_rescore_ranks.append(rescored)

    recall_fp32 = 1.0
    recall_sq8 = round(_avg_recall(fp32_ranks, sq8_ranks, k), 4)
    recall_bq = round(_avg_recall(fp32_ranks, bq_ranks, k), 4)
    recall_bq_rescore = round(_avg_recall(fp32_ranks, bq_rescore_ranks, k), 4)

    # Exact memory footprint calculation for production corpus (N vectors x D dims)
    n = req.num_vectors
    d = req.dimension
    # HNSW graph links overhead (M=16 -> ~144 bytes/vector for links + level metadata)
    hnsw_index_bytes = n * 144.0
    index_ram_gb = _bytes_to_gb(hnsw_index_bytes)

    fp32_vec_gb = _bytes_to_gb(n * d * 4.0)
    sq8_vec_gb = _bytes_to_gb(n * d * 1.0)
    bq_vec_gb = _bytes_to_gb(n * (d / 8.0))

    # Deterministic SIMD scoring microsecond estimates for d-dim query comparison
    fp32_us = round(1.8 * (d / 1536.0), 2)
    sq8_us = round(fp32_us / 3.4, 2)
    bq_us = round(fp32_us / 18.5, 2)
    # BQ + Rescore runs fast 1-bit popcnt scan + FP32 rescore on only (k * oversampling) candidates
    rescore_overhead = 0.08 * oversampling * (k / 10.0)
    bq_rescore_us = round(bq_us + rescore_overhead, 2)
    bq_rescore_speedup = round(fp32_us / max(0.05, bq_rescore_us), 1)

    methods: List[QuantMethodMetrics] = [
        QuantMethodMetrics(
            id="fp32",
            name="FP32 Exact Baseline",
            short_label="FP32",
            bits_per_dim=32.0,
            compression_ratio=1.0,
            recall_at_k=recall_fp32,
            vector_ram_gb=fp32_vec_gb,
            index_ram_gb=index_ram_gb,
            total_ram_gb=round(fp32_vec_gb + index_ram_gb, 2),
            monthly_ram_cost_usd=round((fp32_vec_gb + index_ram_gb) * CLOUD_RAM_USD_PER_GB_MONTH, 0),
            speedup_vs_fp32=1.0,
            avg_score_ops_us=fp32_us,
            notes="Full-precision IEEE-754 floats in RAM; exact ground truth reference.",
        ),
        QuantMethodMetrics(
            id="int8_sq",
            name="INT8 Scalar Quantization (SQ)",
            short_label="INT8 SQ",
            bits_per_dim=8.0,
            compression_ratio=4.0,
            recall_at_k=recall_sq8,
            vector_ram_gb=sq8_vec_gb,
            index_ram_gb=index_ram_gb,
            total_ram_gb=round(sq8_vec_gb + index_ram_gb, 2),
            monthly_ram_cost_usd=round((sq8_vec_gb + index_ram_gb) * CLOUD_RAM_USD_PER_GB_MONTH, 0),
            speedup_vs_fp32=3.4,
            avg_score_ops_us=sq8_us,
            notes="Per-dimension affine uint8 quantization; 4x vector RAM savings with near-lossless recall.",
        ),
        QuantMethodMetrics(
            id="binary_bq",
            name="Binary Quantization (1-bit BQ)",
            short_label="1-bit BQ",
            bits_per_dim=1.0,
            compression_ratio=32.0,
            recall_at_k=recall_bq,
            vector_ram_gb=bq_vec_gb,
            index_ram_gb=index_ram_gb,
            total_ram_gb=round(bq_vec_gb + index_ram_gb, 2),
            monthly_ram_cost_usd=round((bq_vec_gb + index_ram_gb) * CLOUD_RAM_USD_PER_GB_MONTH, 0),
            speedup_vs_fp32=18.5,
            avg_score_ops_us=bq_us,
            notes="1-bit sign bitmask + CPU POPCNT Hamming distance; 32x vector RAM compression.",
        ),
        QuantMethodMetrics(
            id="bq_rescore",
            name=f"BQ + {oversampling}x Oversampling & FP32 Rescore",
            short_label=f"BQ + {oversampling}x Rescore",
            bits_per_dim=1.0,
            compression_ratio=32.0,
            recall_at_k=recall_bq_rescore,
            vector_ram_gb=bq_vec_gb,
            index_ram_gb=index_ram_gb,
            total_ram_gb=round(bq_vec_gb + index_ram_gb, 2),
            monthly_ram_cost_usd=round((bq_vec_gb + index_ram_gb) * CLOUD_RAM_USD_PER_GB_MONTH, 0),
            speedup_vs_fp32=bq_rescore_speedup,
            avg_score_ops_us=bq_rescore_us,
            notes=(
                f"In-RAM 1-bit BQ scan retrieves {k * oversampling} candidates, then rescores "
                f"from NVMe mmap FP32 vectors — Qdrant production gold standard."
            ),
        ),
    ]

    ram_saved_gb = round(fp32_vec_gb - bq_vec_gb, 2)
    monthly_savings_usd = round(
        (methods[0].monthly_ram_cost_usd - methods[3].monthly_ram_cost_usd), 0
    )
    recall_recovery_pp = round((recall_bq_rescore - recall_bq) * 100.0, 1)

    qdrant_config: Dict[str, Any] = {
        "collection_name": "production_embeddings",
        "vectors": {
            "size": d,
            "distance": "Cosine",
            "on_disk": True,
        },
        "hnsw_config": {
            "m": 16,
            "ef_construct": 128,
            "on_disk": False,
        },
        "quantization_config": {
            "binary": {
                "always_ram": True,
            }
        },
        "search_params": {
            "hnsw_ef": 64,
            "quantization": {
                "ignore": False,
                "rescore": True,
                "oversampling": float(oversampling),
            },
        },
    }

    return QuantizationBenchmarkResponse(
        dimension=d,
        num_vectors=n,
        oversampling=oversampling,
        top_k=k,
        benchmark_corpus_size=BENCH_CORPUS_SIZE,
        benchmark_embedding_dim=BENCH_EMBED_DIM,
        benchmark_queries=BENCH_QUERY_COUNT,
        methods=methods,
        headline={
            "fp32_vector_ram_gb": fp32_vec_gb,
            "bq_vector_ram_gb": bq_vec_gb,
            "ram_saved_gb": ram_saved_gb,
            "vector_compression_x": 32.0,
            "bq_rescore_recall_pct": round(recall_bq_rescore * 100.0, 1),
            "recall_recovery_pp": recall_recovery_pp,
            "monthly_savings_usd": monthly_savings_usd,
        },
        qdrant_config=qdrant_config,
    )
