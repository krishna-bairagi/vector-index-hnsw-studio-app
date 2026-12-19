export type FilterMode = "none" | "post_filter" | "filter_aware";

export interface PayloadFilter {
  category: string | null;
  verified_only: boolean;
  min_year: number | null;
  latency_tier: string | null;
}

export interface VectorPoint {
  id: string;
  index: number;
  title: string;
  x: number;
  y: number;
  category: string;
  cluster_color: string;
  year: number;
  latency_tier: string;
  verified: boolean;
  embedding_norm: number;
  embedding_preview: number[];
}

export interface ClusterMeta {
  name: string;
  color: string;
  center_x: number;
  center_y: number;
  count: number;
}

export interface PresetQuery {
  id: string;
  label: string;
  description: string;
  query_x: number;
  query_y: number;
  m: number;
  ef_search: number;
  top_k: number;
  filter_mode: FilterMode;
  payload_filter: PayloadFilter;
}

export interface DatasetResponse {
  total_points: number;
  embedding_dim: number;
  clusters: ClusterMeta[];
  points: VectorPoint[];
  filter_options: {
    categories: string[];
    years: number[];
    latency_tiers: string[];
  };
  presets: PresetQuery[];
}

export interface HopTraceItem {
  step: number;
  layer: number;
  from_id: string | null;
  to_id: string;
  distance: number;
  action: string;
  matches_filter: boolean;
}

export interface SearchNeighbor {
  rank: number;
  id: string;
  title: string;
  category: string;
  cluster_color: string;
  year: number;
  latency_tier: string;
  verified: boolean;
  distance: number;
  similarity: number;
  is_ground_truth: boolean;
  matches_filter: boolean;
}

export interface ModeComparison {
  post_filter_recall: number;
  post_filter_returned: number;
  filter_aware_recall: number;
  filter_aware_returned: number;
  recall_lift_pct: number;
  summary: string;
}

export interface HNSWSearchRequest {
  query_x: number;
  query_y: number;
  m: number;
  ef_construction: number;
  ef_search: number;
  top_k: number;
  filter_mode: FilterMode;
  payload_filter: PayloadFilter;
}

export interface HNSWSearchResponse {
  query_x: number;
  query_y: number;
  m: number;
  ef_construction: number;
  ef_search: number;
  top_k: number;
  filter_mode: FilterMode;
  active_filter: PayloadFilter;
  entry_point_id: string;
  max_layer: number;
  node_layers: Record<string, number>;
  edges_by_layer: Record<string, [string, string][]>;
  hop_trace: HopTraceItem[];
  visited_ids: string[];
  matching_filter_ids: string[];
  ground_truth_ids: string[];
  results: SearchNeighbor[];
  metrics: {
    recall_at_k: number;
    recall_pct: number;
    distance_ops: number;
    brute_force_ops: number;
    ops_saved_pct: number;
    hops_count: number;
    layers_traversed: number[];
    filter_selectivity_pct: number;
    matched_corpus_count: number;
    returned_count: number;
    requested_k: number;
    ground_truth_count: number;
  };
  filter_comparison: ModeComparison | null;
}

export interface QuantMethodMetrics {
  id: string;
  name: string;
  short_label: string;
  bits_per_dim: number;
  compression_ratio: number;
  recall_at_k: number;
  vector_ram_gb: number;
  index_ram_gb: number;
  total_ram_gb: number;
  monthly_ram_cost_usd: number;
  speedup_vs_fp32: number;
  avg_score_ops_us: number;
  notes: string;
}

export interface QuantizationBenchmarkRequest {
  dimension: number;
  num_vectors: number;
  oversampling: number;
  top_k: number;
}

export interface QuantizationBenchmarkResponse {
  dimension: number;
  num_vectors: number;
  oversampling: number;
  top_k: number;
  benchmark_corpus_size: number;
  benchmark_embedding_dim: number;
  benchmark_queries: number;
  methods: QuantMethodMetrics[];
  headline: {
    fp32_vector_ram_gb: number;
    bq_vector_ram_gb: number;
    ram_saved_gb: number;
    vector_compression_x: number;
    bq_rescore_recall_pct: number;
    recall_recovery_pp: number;
    monthly_savings_usd: number;
  };
  qdrant_config: Record<string, unknown>;
}

export interface ParetoPoint {
  id: string;
  m: number;
  ef_search: number;
  recall_at_k: number;
  avg_dist_ops: number;
  brute_force_ops: number;
  ops_saved_pct: number;
  avg_hops: number;
  p95_latency_ms: number;
  qps_per_core: number;
  graph_ram_mb_per_1m: number;
  is_pareto_optimal: boolean;
}

export interface ParetoSweepResponse {
  top_k: number;
  dimension: number;
  query_count: number;
  m_values: number[];
  ef_values: number[];
  points: ParetoPoint[];
  pareto_frontier_ids: string[];
  recommended_sla_point: ParetoPoint;
  summary: {
    pareto_count: number;
    total_configs: number;
    max_recall_pct: number;
    min_p95_latency_ms: number;
    sla_target_pct: number;
  };
}
