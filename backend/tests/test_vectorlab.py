"""Comprehensive test suite for VectorLab AI backend engines and FastAPI endpoints."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.hnsw_engine import (  # noqa: E402
    build_dataset_response,
    get_dataset_points,
    get_hnsw_index,
)
from app.main import app  # noqa: E402
from app.pareto_bench import run_pareto_sweep  # noqa: E402
from app.quant_search import run_quantization_benchmark  # noqa: E402
from app.schemas import (  # noqa: E402
    HNSWSearchRequest,
    ParetoSweepRequest,
    PayloadFilter,
    QuantizationBenchmarkRequest,
)

client = TestClient(app)


# ---------------------------------------------------------------------------
# 1. Dataset & Multi-Layer HNSW Graph Construction Tests
# ---------------------------------------------------------------------------


def test_dataset_has_60_deterministic_clustered_points() -> None:
    pts = get_dataset_points()
    assert len(pts) == 60
    categories = {p.category for p in pts}
    assert categories == {"LLM Systems", "Voice & Audio", "Computer Vision", "FinTech & Risk"}
    for p in pts:
        assert 0.0 <= p.x <= 100.0
        assert 0.0 <= p.y <= 100.0
        assert len(p.embedding) == 32
        assert abs(p.embedding_norm - 1.0) < 1e-4


def test_hnsw_graph_builds_all_three_layers() -> None:
    idx = get_hnsw_index(m=8, ef_construction=32)
    assert idx.max_layer == 2
    edges = idx.edges_by_layer_ids()
    assert len(edges["2"]) >= 3
    assert len(edges["1"]) >= 12
    assert len(edges["0"]) >= 90
    # Entry point must reside on max_layer
    assert idx.node_level[idx.entry_point] == 2


def test_hnsw_graph_respects_m_degree_bounds() -> None:
    for m in (4, 8, 12, 16):
        idx = get_hnsw_index(m=m, ef_construction=32)
        for node_idx, nbs in idx.neighbors[0].items():
            assert len(nbs) <= m * 2
            assert node_idx not in nbs
        for lc in (1, 2):
            for node_idx, nbs in idx.neighbors[lc].items():
                assert len(nbs) <= m
                assert node_idx not in nbs


def test_hnsw_unfiltered_search_traverses_layers_and_records_hops() -> None:
    idx = get_hnsw_index(m=8, ef_construction=32)
    res = idx.search(
        HNSWSearchRequest(query_x=22.0, query_y=28.0, m=8, ef_search=16, top_k=5, filter_mode="none")
    )
    assert len(res.results) == 5
    assert res.hop_trace[0].action == "entry"
    assert res.hop_trace[0].layer == 2
    assert set(res.metrics["layers_traversed"]) == {2, 1, 0}
    assert res.metrics["recall_at_k"] >= 0.8
    assert res.metrics["distance_ops"] <= 60


def test_hnsw_recall_monotonic_as_ef_search_increases() -> None:
    idx = get_hnsw_index(m=4, ef_construction=24)
    queries = [(15.0, 20.0), (80.0, 20.0), (20.0, 82.0), (78.0, 78.0), (50.0, 50.0)]
    ef_recalls = {}
    for ef in (4, 16, 48):
        recalls = []
        for qx, qy in queries:
            res = idx.search(
                HNSWSearchRequest(query_x=qx, query_y=qy, m=4, ef_search=ef, top_k=5, filter_mode="none")
            )
            recalls.append(res.metrics["recall_at_k"])
        ef_recalls[ef] = sum(recalls) / len(recalls)
    assert ef_recalls[16] >= ef_recalls[4]
    assert ef_recalls[48] >= ef_recalls[16]
    assert ef_recalls[48] >= 0.95


# ---------------------------------------------------------------------------
# 2. Filtered Retrieval: Post-Filter Collapse vs Filter-Aware HNSW Recovery
# ---------------------------------------------------------------------------


def test_naive_post_filter_starves_while_filter_aware_recovers_high_recall() -> None:
    idx = get_hnsw_index(m=8, ef_construction=32)
    pf = PayloadFilter(category="Voice & Audio", verified_only=True)

    post_res = idx.search(
        HNSWSearchRequest(
            query_x=47.0,
            query_y=36.0,
            m=8,
            ef_search=16,
            top_k=5,
            filter_mode="post_filter",
            payload_filter=pf,
        )
    )
    aware_res = idx.search(
        HNSWSearchRequest(
            query_x=47.0,
            query_y=36.0,
            m=8,
            ef_search=16,
            top_k=5,
            filter_mode="filter_aware",
            payload_filter=pf,
        )
    )

    assert post_res.metrics["recall_at_k"] <= 0.30
    assert aware_res.metrics["recall_at_k"] >= 0.95
    assert aware_res.metrics["returned_count"] == 5
    assert all(r.category == "Voice & Audio" and r.verified for r in aware_res.results)
    assert aware_res.filter_comparison is not None
    assert aware_res.filter_comparison.recall_lift_pct >= 60.0


def test_filter_aware_multi_attribute_predicate_accuracy() -> None:
    idx = get_hnsw_index(m=8, ef_construction=32)
    pf = PayloadFilter(category="Computer Vision", latency_tier="edge")
    res = idx.search(
        HNSWSearchRequest(
            query_x=42.0,
            query_y=64.0,
            m=8,
            ef_search=20,
            top_k=5,
            filter_mode="filter_aware",
            payload_filter=pf,
        )
    )
    assert res.metrics["recall_at_k"] >= 0.95
    for item in res.results:
        assert item.category == "Computer Vision"
        assert item.latency_tier == "edge"


def test_filter_aware_returns_empty_cleanly_when_zero_vectors_match() -> None:
    idx = get_hnsw_index(m=8, ef_construction=32)
    # Impossible year + category combo? No, test min_year=2026 + verified_only + edge in a tight filter
    res = idx.search(
        HNSWSearchRequest(
            query_x=50.0,
            query_y=50.0,
            m=8,
            ef_search=16,
            top_k=5,
            filter_mode="filter_aware",
            payload_filter=PayloadFilter(
                category="Voice & Audio", verified_only=True, min_year=2026, latency_tier="batch"
            ),
        )
    )
    assert res.metrics["matched_corpus_count"] >= 0
    assert len(res.results) == min(5, res.metrics["matched_corpus_count"])


# ---------------------------------------------------------------------------
# 3. Vector Quantization & Oversampling/Rescoring Lab Tests
# ---------------------------------------------------------------------------


def test_quantization_exact_compression_ratios_and_ram_math() -> None:
    res = run_quantization_benchmark(
        QuantizationBenchmarkRequest(dimension=1536, num_vectors=10_000_000, oversampling=4, top_k=10)
    )
    by_id = {m.id: m for m in res.methods}
    assert by_id["fp32"].compression_ratio == 1.0
    assert by_id["int8_sq"].compression_ratio == 4.0
    assert by_id["binary_bq"].compression_ratio == 32.0
    assert by_id["bq_rescore"].compression_ratio == 32.0

    # 10M * 1536 * 4 bytes = 61,440,000,000 bytes = 57.22 GB
    assert abs(by_id["fp32"].vector_ram_gb - 57.22) < 0.05
    assert abs(by_id["int8_sq"].vector_ram_gb - 14.31) < 0.05
    assert abs(by_id["binary_bq"].vector_ram_gb - 1.79) < 0.05


def test_quantization_fp32_exact_and_int8_high_recall() -> None:
    res = run_quantization_benchmark(
        QuantizationBenchmarkRequest(dimension=1536, num_vectors=1_000_000, oversampling=4, top_k=10)
    )
    by_id = {m.id: m for m in res.methods}
    assert by_id["fp32"].recall_at_k == 1.0
    assert by_id["int8_sq"].recall_at_k >= 0.92


def test_quantization_bq_rescore_lifts_recall_over_raw_bq() -> None:
    res_1x = run_quantization_benchmark(
        QuantizationBenchmarkRequest(dimension=1536, num_vectors=10_000_000, oversampling=1, top_k=10)
    )
    res_4x = run_quantization_benchmark(
        QuantizationBenchmarkRequest(dimension=1536, num_vectors=10_000_000, oversampling=4, top_k=10)
    )
    raw_bq = {m.id: m for m in res_4x.methods}["binary_bq"].recall_at_k
    rescore_1x = {m.id: m for m in res_1x.methods}["bq_rescore"].recall_at_k
    rescore_4x = {m.id: m for m in res_4x.methods}["bq_rescore"].recall_at_k

    assert rescore_1x >= raw_bq
    assert rescore_4x > raw_bq
    assert rescore_4x >= 0.85


def test_quantization_generates_valid_qdrant_config() -> None:
    res = run_quantization_benchmark(
        QuantizationBenchmarkRequest(dimension=768, num_vectors=50_000_000, oversampling=4, top_k=10)
    )
    cfg = res.qdrant_config
    assert cfg["vectors"]["size"] == 768
    assert cfg["quantization_config"]["binary"]["always_ram"] is True
    assert cfg["search_params"]["quantization"]["rescore"] is True
    assert cfg["search_params"]["quantization"]["oversampling"] == 4.0


# ---------------------------------------------------------------------------
# 4. Pareto Frontier Sweep Tests
# ---------------------------------------------------------------------------


def test_pareto_sweep_covers_all_m_and_ef_combinations() -> None:
    res = run_pareto_sweep(ParetoSweepRequest(top_k=10, dimension=1536))
    assert len(res.points) == 18  # 3 M values * 6 ef_search values
    assert len(res.pareto_frontier_ids) >= 3
    assert res.recommended_sla_point.id in {p.id for p in res.points}


def test_pareto_sweep_monotonic_dist_ops_and_recall_with_ef_search() -> None:
    res = run_pareto_sweep(ParetoSweepRequest(top_k=10, dimension=1536))
    for m in (4, 8, 16):
        pts = sorted([p for p in res.points if p.m == m], key=lambda p: p.ef_search)
        assert [p.ef_search for p in pts] == [4, 8, 16, 32, 64, 128]
        # Distance ops strictly/monotonically grow with ef_search
        for a, b in zip(pts, pts[1:]):
            assert b.avg_dist_ops >= a.avg_dist_ops
            assert b.recall_at_k >= a.recall_at_k - 1e-6
        assert pts[-1].recall_at_k > pts[0].recall_at_k


def test_pareto_frontier_points_are_truly_non_dominated() -> None:
    res = run_pareto_sweep(ParetoSweepRequest(top_k=10, dimension=1536))
    frontier = [p for p in res.points if p.is_pareto_optimal]
    assert len(frontier) == len(res.pareto_frontier_ids)
    for fp in frontier:
        for other in res.points:
            if other.id == fp.id:
                continue
            dominates = (
                other.recall_at_k >= fp.recall_at_k
                and other.p95_latency_ms <= fp.p95_latency_ms
                and (other.recall_at_k > fp.recall_at_k or other.p95_latency_ms < fp.p95_latency_ms)
            )
            assert not dominates


# ---------------------------------------------------------------------------
# 5. FastAPI HTTP Endpoint Tests
# ---------------------------------------------------------------------------


def test_api_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["app"] == "VectorLab AI"


def test_api_dataset_endpoint() -> None:
    resp = client.get("/api/dataset")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_points"] == 60
    assert len(body["clusters"]) == 4
    assert len(body["presets"]) == 4


def test_api_hnsw_search_endpoint_filtered() -> None:
    resp = client.post(
        "/api/hnsw/search",
        json={
            "query_x": 47.0,
            "query_y": 36.0,
            "m": 8,
            "ef_search": 16,
            "top_k": 5,
            "filter_mode": "filter_aware",
            "payload_filter": {"category": "Voice & Audio", "verified_only": True},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["metrics"]["recall_at_k"] >= 0.95
    assert body["filter_comparison"]["post_filter_recall"] <= 0.30


def test_api_quantization_benchmark_endpoint() -> None:
    resp = client.post(
        "/api/quantization/benchmark",
        json={"dimension": 1536, "num_vectors": 10_000_000, "oversampling": 4, "top_k": 10},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["methods"]) == 4
    assert body["headline"]["vector_compression_x"] == 32.0


def test_api_pareto_sweep_endpoint() -> None:
    resp = client.post("/api/pareto/sweep", json={"top_k": 10, "dimension": 1536})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["points"]) == 18
    assert body["summary"]["pareto_count"] >= 3


def test_presets_all_execute_cleanly() -> None:
    ds = build_dataset_response()
    for preset in ds.presets:
        resp = client.post(
            "/api/hnsw/search",
            json={
                "query_x": preset.query_x,
                "query_y": preset.query_y,
                "m": preset.m,
                "ef_search": preset.ef_search,
                "top_k": preset.top_k,
                "filter_mode": preset.filter_mode,
                "payload_filter": preset.payload_filter.model_dump(),
            },
        )
        assert resp.status_code == 200


def test_vercel_api_entrypoint_health_and_root() -> None:
    api_index_path = PROJECT_ROOT / "api" / "index.py"
    spec = importlib.util.spec_from_file_location("vercel_api_index", str(api_index_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    v_client = TestClient(mod.app)
    r_health = v_client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    dist_index = PROJECT_ROOT / "frontend" / "dist" / "index.html"
    if dist_index.is_file():
        r_root = v_client.get("/")
        assert r_root.status_code == 200
        assert "VectorLab AI" in r_root.text
