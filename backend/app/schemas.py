"""Pydantic schemas for VectorLab AI API endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


FilterMode = Literal["none", "post_filter", "filter_aware"]


class PayloadFilter(BaseModel):
    category: Optional[str] = Field(
        default=None,
        description="Cluster category filter, e.g. 'Voice & Audio'",
    )
    verified_only: bool = Field(
        default=False,
        description="When true, only match vectors with payload.verified == True",
    )
    min_year: Optional[int] = Field(
        default=None,
        ge=2023,
        le=2026,
        description="Minimum publication/index year",
    )
    latency_tier: Optional[str] = Field(
        default=None,
        description="Latency tier filter: 'edge', 'realtime', or 'batch'",
    )


class HNSWSearchRequest(BaseModel):
    query_x: float = Field(default=46.0, ge=0.0, le=100.0)
    query_y: float = Field(default=42.0, ge=0.0, le=100.0)
    m: int = Field(default=8, ge=4, le=16)
    ef_construction: int = Field(default=32, ge=16, le=64)
    ef_search: int = Field(default=16, ge=4, le=64)
    top_k: int = Field(default=5, ge=1, le=15)
    filter_mode: FilterMode = Field(default="none")
    payload_filter: Optional[PayloadFilter] = Field(default=None)


class VectorPointOut(BaseModel):
    id: str
    index: int
    title: str
    x: float
    y: float
    category: str
    cluster_color: str
    year: int
    latency_tier: str
    verified: bool
    embedding_norm: float
    embedding_preview: List[float]


class PresetQueryOut(BaseModel):
    id: str
    label: str
    description: str
    query_x: float
    query_y: float
    m: int
    ef_search: int
    top_k: int
    filter_mode: FilterMode
    payload_filter: PayloadFilter


class DatasetResponse(BaseModel):
    total_points: int
    embedding_dim: int
    clusters: List[Dict[str, Any]]
    points: List[VectorPointOut]
    filter_options: Dict[str, Any]
    presets: List[PresetQueryOut]


class HopTraceItem(BaseModel):
    step: int
    layer: int
    from_id: Optional[str]
    to_id: str
    distance: float
    action: str
    matches_filter: bool


class SearchNeighborOut(BaseModel):
    rank: int
    id: str
    title: str
    category: str
    cluster_color: str
    year: int
    latency_tier: str
    verified: bool
    distance: float
    similarity: float
    is_ground_truth: bool
    matches_filter: bool


class ModeComparisonOut(BaseModel):
    post_filter_recall: float
    post_filter_returned: int
    filter_aware_recall: float
    filter_aware_returned: int
    recall_lift_pct: float
    summary: str


class HNSWSearchResponse(BaseModel):
    query_x: float
    query_y: float
    m: int
    ef_construction: int
    ef_search: int
    top_k: int
    filter_mode: FilterMode
    active_filter: PayloadFilter
    entry_point_id: str
    max_layer: int
    node_layers: Dict[str, int]
    edges_by_layer: Dict[str, List[List[str]]]
    hop_trace: List[HopTraceItem]
    visited_ids: List[str]
    matching_filter_ids: List[str]
    ground_truth_ids: List[str]
    results: List[SearchNeighborOut]
    metrics: Dict[str, Any]
    filter_comparison: Optional[ModeComparisonOut]


class QuantizationBenchmarkRequest(BaseModel):
    dimension: int = Field(default=1536, ge=128, le=4096)
    num_vectors: int = Field(default=10_000_000, ge=100_000, le=500_000_000)
    oversampling: int = Field(default=4, ge=1, le=8)
    top_k: int = Field(default=10, ge=5, le=20)


class QuantMethodMetrics(BaseModel):
    id: str
    name: str
    short_label: str
    bits_per_dim: float
    compression_ratio: float
    recall_at_k: float
    vector_ram_gb: float
    index_ram_gb: float
    total_ram_gb: float
    monthly_ram_cost_usd: float
    speedup_vs_fp32: float
    avg_score_ops_us: float
    notes: str


class QuantizationBenchmarkResponse(BaseModel):
    dimension: int
    num_vectors: int
    oversampling: int
    top_k: int
    benchmark_corpus_size: int
    benchmark_embedding_dim: int
    benchmark_queries: int
    methods: List[QuantMethodMetrics]
    headline: Dict[str, Any]
    qdrant_config: Dict[str, Any]


class ParetoSweepRequest(BaseModel):
    top_k: int = Field(default=10, ge=3, le=15)
    dimension: int = Field(default=1536, ge=384, le=3072)


class ParetoPointOut(BaseModel):
    id: str
    m: int
    ef_search: int
    recall_at_k: float
    avg_dist_ops: float
    brute_force_ops: int
    ops_saved_pct: float
    avg_hops: float
    p95_latency_ms: float
    qps_per_core: int
    graph_ram_mb_per_1m: float
    is_pareto_optimal: bool


class ParetoSweepResponse(BaseModel):
    top_k: int
    dimension: int
    query_count: int
    m_values: List[int]
    ef_values: List[int]
    points: List[ParetoPointOut]
    pareto_frontier_ids: List[str]
    recommended_sla_point: ParetoPointOut
    summary: Dict[str, Any]
