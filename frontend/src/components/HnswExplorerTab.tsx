import React, { useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Crosshair,
  Filter,
  GitBranch,
  Layers,
  ShieldCheck,
  Sliders,
  Sparkles,
  Zap,
} from "lucide-react";
import type {
  DatasetResponse,
  FilterMode,
  HNSWSearchResponse,
  PayloadFilter,
  PresetQuery,
  VectorPoint,
} from "../types";

interface HnswExplorerTabProps {
  dataset: DatasetResponse;
  searchResult: HNSWSearchResponse | null;
  loading: boolean;
  queryX: number;
  queryY: number;
  m: number;
  efSearch: number;
  topK: number;
  filterMode: FilterMode;
  payloadFilter: PayloadFilter;
  activePresetId: string | null;
  onSelectPreset: (preset: PresetQuery) => void;
  onMoveQuery: (qx: number, qy: number) => void;
  onChangeM: (m: number) => void;
  onChangeEfSearch: (ef: number) => void;
  onChangeTopK: (k: number) => void;
  onChangeFilterMode: (mode: FilterMode) => void;
  onChangePayloadFilter: (pf: PayloadFilter) => void;
}

const SVG_W = 640;
const SVG_H = 460;
const PAD_X = 34;
const PAD_Y = 30;

function toSvgX(x: number): number {
  return PAD_X + (x / 100) * (SVG_W - PAD_X * 2);
}

function toSvgY(y: number): number {
  return PAD_Y + (y / 100) * (SVG_H - PAD_Y * 2);
}

function fromSvgX(px: number): number {
  const raw = ((px - PAD_X) / (SVG_W - PAD_X * 2)) * 100;
  return Math.round(Math.max(2, Math.min(98, raw)) * 10) / 10;
}

function fromSvgY(py: number): number {
  const raw = ((py - PAD_Y) / (SVG_H - PAD_Y * 2)) * 100;
  return Math.round(Math.max(2, Math.min(98, raw)) * 10) / 10;
}

function actionLabel(action: string): string {
  switch (action) {
    case "entry":
      return "ENTRY";
    case "greedy_hop":
      return "GREEDY";
    case "layer_descent":
      return "DROP";
    case "beam_visit":
      return "BEAM";
    case "candidate_accepted":
      return "ACCEPT";
    case "bridge_hop":
      return "BRIDGE";
    case "acorn_2hop":
      return "2-HOP";
    case "payload_index_jump":
      return "IDX JUMP";
    default:
      return action.toUpperCase();
  }
}

export const HnswExplorerTab: React.FC<HnswExplorerTabProps> = ({
  dataset,
  searchResult,
  loading,
  queryX,
  queryY,
  m,
  efSearch,
  topK,
  filterMode,
  payloadFilter,
  activePresetId,
  onSelectPreset,
  onMoveQuery,
  onChangeM,
  onChangeEfSearch,
  onChangeTopK,
  onChangeFilterMode,
  onChangePayloadFilter,
}) => {
  const [showL0, setShowL0] = useState(true);
  const [showL1, setShowL1] = useState(true);
  const [showL2, setShowL2] = useState(true);
  const [showBeam, setShowBeam] = useState(true);
  const [hoveredPoint, setHoveredPoint] = useState<VectorPoint | null>(null);

  const pointMap = useMemo(() => {
    const map = new Map<string, VectorPoint>();
    for (const pt of dataset.points) {
      map.set(pt.id, pt);
    }
    return map;
  }, [dataset.points]);

  const matchingSet = useMemo(
    () => new Set(searchResult?.matching_filter_ids ?? dataset.points.map((p) => p.id)),
    [searchResult, dataset.points]
  );
  const visitedSet = useMemo(() => new Set(searchResult?.visited_ids ?? []), [searchResult]);
  const returnedSet = useMemo(
    () => new Set((searchResult?.results ?? []).map((r) => r.id)),
    [searchResult]
  );
  const groundTruthSet = useMemo(() => new Set(searchResult?.ground_truth_ids ?? []), [searchResult]);

  const filterActive =
    filterMode !== "none" &&
    Boolean(
      payloadFilter.category ||
        payloadFilter.verified_only ||
        payloadFilter.min_year !== null ||
        payloadFilter.latency_tier
    );

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const scaleX = SVG_W / rect.width;
    const scaleY = SVG_H / rect.height;
    const sx = (e.clientX - rect.left) * scaleX;
    const sy = (e.clientY - rect.top) * scaleY;
    onMoveQuery(fromSvgX(sx), fromSvgY(sy));
  };

  // Build ordered visual hop edges (distinct from->to transitions)
  const hopSegments = useMemo(() => {
    if (!searchResult) return [];
    return searchResult.hop_trace.filter((h) => h.from_id && h.from_id !== h.to_id);
  }, [searchResult]);

  const recallPct = searchResult ? searchResult.metrics.recall_pct : 0;
  const recallTone =
    recallPct >= 90 ? "text-emerald" : recallPct >= 60 ? "text-amber" : "text-rose";

  return (
    <div className="tab-stack">
      {/* Preset Scenario Bar */}
      <section className="panel preset-bar">
        <div className="preset-bar-header">
          <div className="section-label">
            <Sparkles size={14} className="text-cyan" />
            <span>Interactive Scenarios</span>
          </div>
          <span className="hint-chip mono">
            <Crosshair size={12} /> Click anywhere on graph canvas to relocate query Q({queryX.toFixed(1)}, {queryY.toFixed(1)})
          </span>
        </div>
        <div className="pill-row">
          {dataset.presets.map((preset) => {
            const isActive = activePresetId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                className={`preset-pill ${isActive ? "active" : ""}`}
                onClick={() => onSelectPreset(preset)}
                title={preset.description}
              >
                <span className="preset-pill-title">{preset.label}</span>
                <span className={`mode-dot mode-${preset.filter_mode}`} />
              </button>
            );
          })}
        </div>
      </section>

      {/* Main 2-Column Explorer */}
      <div className="explorer-grid">
        {/* Left: Interactive Multi-Layer HNSW Graph Canvas + KPIs */}
        <div className="explorer-left">
          <section className="panel canvas-panel">
            <div className="panel-header wrap-header">
              <div>
                <h2 className="panel-title">
                  <GitBranch size={16} className="text-cyan inline-icon" />
                  Multi-Layer HNSW Graph Canvas
                </h2>
                <p className="panel-subtitle">
                  60 semantic vectors · Entry Hub{" "}
                  <span className="mono text-violet">{searchResult?.entry_point_id ?? "vec-02"}</span>{" "}
                  (Layer {searchResult?.max_layer ?? 2}) → Layer 1 → Layer 0
                </p>
              </div>
              <div className="layer-toggles">
                <button
                  type="button"
                  className={`toggle-chip ${showL2 ? "on-violet" : ""}`}
                  onClick={() => setShowL2((v) => !v)}
                >
                  L2 Hubs
                </button>
                <button
                  type="button"
                  className={`toggle-chip ${showL1 ? "on-amber" : ""}`}
                  onClick={() => setShowL1((v) => !v)}
                >
                  L1 Highway
                </button>
                <button
                  type="button"
                  className={`toggle-chip ${showL0 ? "on-slate" : ""}`}
                  onClick={() => setShowL0((v) => !v)}
                >
                  L0 Mesh
                </button>
                <button
                  type="button"
                  className={`toggle-chip ${showBeam ? "on-cyan" : ""}`}
                  onClick={() => setShowBeam((v) => !v)}
                >
                  Traversal Path
                </button>
              </div>
            </div>

            <div className="svg-stage">
              <svg
                viewBox={`0 0 ${SVG_W} ${SVG_H}`}
                className="hnsw-svg"
                role="img"
                aria-label="Interactive HNSW Multi-Layer Graph"
                onClick={handleSvgClick}
              >
                <defs>
                  <pattern id="vecGrid" width="32" height="32" patternUnits="userSpaceOnUse">
                    <path
                      d="M 32 0 L 0 0 0 32"
                      fill="none"
                      stroke="rgba(148,163,184,0.07)"
                      strokeWidth="1"
                    />
                  </pattern>
                  <marker
                    id="arrow-violet"
                    viewBox="0 0 10 10"
                    refX="8"
                    refY="5"
                    markerWidth="5"
                    markerHeight="5"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#a78bfa" />
                  </marker>
                  <marker
                    id="arrow-amber"
                    viewBox="0 0 10 10"
                    refX="8"
                    refY="5"
                    markerWidth="5"
                    markerHeight="5"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#fbbf24" />
                  </marker>
                  <marker
                    id="arrow-cyan"
                    viewBox="0 0 10 10"
                    refX="8"
                    refY="5"
                    markerWidth="4.5"
                    markerHeight="4.5"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#22d3ee" />
                  </marker>
                  <marker
                    id="arrow-emerald"
                    viewBox="0 0 10 10"
                    refX="8"
                    refY="5"
                    markerWidth="5"
                    markerHeight="5"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#34d399" />
                  </marker>
                </defs>

                {/* Grid backdrop */}
                <rect x="0" y="0" width={SVG_W} height={SVG_H} fill="url(#vecGrid)" rx="12" />

                {/* Cluster territory halos */}
                {dataset.clusters.map((cluster) => (
                  <g key={cluster.name} className="pointer-none">
                    <ellipse
                      cx={toSvgX(cluster.center_x)}
                      cy={toSvgY(cluster.center_y)}
                      rx="108"
                      ry="78"
                      fill={cluster.color}
                      fillOpacity="0.045"
                      stroke={cluster.color}
                      strokeOpacity="0.16"
                      strokeDasharray="4 4"
                      strokeWidth="1"
                    />
                    <text
                      x={toSvgX(cluster.center_x)}
                      y={toSvgY(cluster.center_y) - 64}
                      textAnchor="middle"
                      fill={cluster.color}
                      fillOpacity="0.72"
                      fontSize="10.5"
                      fontWeight="600"
                      letterSpacing="0.04em"
                    >
                      {cluster.name.toUpperCase()}
                    </text>
                  </g>
                ))}

                {/* Layer 0 Mesh Edges */}
                {showL0 &&
                  searchResult?.edges_by_layer["0"]?.map(([uId, vId]) => {
                    const u = pointMap.get(uId);
                    const v = pointMap.get(vId);
                    if (!u || !v) return null;
                    return (
                      <line
                        key={`l0-${uId}-${vId}`}
                        x1={toSvgX(u.x)}
                        y1={toSvgY(u.y)}
                        x2={toSvgX(v.x)}
                        y2={toSvgY(v.y)}
                        stroke="rgba(148, 163, 184, 0.16)"
                        strokeWidth="0.9"
                      />
                    );
                  })}

                {/* Layer 1 Regional Highway Edges */}
                {showL1 &&
                  searchResult?.edges_by_layer["1"]?.map(([uId, vId]) => {
                    const u = pointMap.get(uId);
                    const v = pointMap.get(vId);
                    if (!u || !v) return null;
                    return (
                      <line
                        key={`l1-${uId}-${vId}`}
                        x1={toSvgX(u.x)}
                        y1={toSvgY(u.y)}
                        x2={toSvgX(v.x)}
                        y2={toSvgY(v.y)}
                        stroke="rgba(251, 191, 36, 0.34)"
                        strokeWidth="1.3"
                        strokeDasharray="4 3"
                      />
                    );
                  })}

                {/* Layer 2 Express Hub Edges */}
                {showL2 &&
                  searchResult?.edges_by_layer["2"]?.map(([uId, vId]) => {
                    const u = pointMap.get(uId);
                    const v = pointMap.get(vId);
                    if (!u || !v) return null;
                    return (
                      <line
                        key={`l2-${uId}-${vId}`}
                        x1={toSvgX(u.x)}
                        y1={toSvgY(u.y)}
                        x2={toSvgX(v.x)}
                        y2={toSvgY(v.y)}
                        stroke="rgba(167, 139, 250, 0.52)"
                        strokeWidth="1.9"
                      />
                    );
                  })}

                {/* Ordered Glowing Traversal Path Hops */}
                {showBeam &&
                  hopSegments.map((hop) => {
                    const u = hop.from_id ? pointMap.get(hop.from_id) : undefined;
                    const v = pointMap.get(hop.to_id);
                    if (!u || !v) return null;

                    const isJump = hop.action === "payload_index_jump" || hop.action === "acorn_2hop";
                    const strokeColor = isJump
                      ? "#34d399"
                      : hop.layer === 2
                      ? "#a78bfa"
                      : hop.layer === 1
                      ? "#fbbf24"
                      : "#22d3ee";
                    const marker = isJump
                      ? "url(#arrow-emerald)"
                      : hop.layer === 2
                      ? "url(#arrow-violet)"
                      : hop.layer === 1
                      ? "url(#arrow-amber)"
                      : "url(#arrow-cyan)";
                    const width = hop.layer >= 1 || isJump ? 2.4 : 1.55;
                    const opacity = hop.layer >= 1 || isJump ? 0.95 : 0.62;

                    return (
                      <line
                        key={`hop-${hop.step}`}
                        x1={toSvgX(u.x)}
                        y1={toSvgY(u.y)}
                        x2={toSvgX(v.x)}
                        y2={toSvgY(v.y)}
                        stroke={strokeColor}
                        strokeOpacity={opacity}
                        strokeWidth={width}
                        strokeDasharray={isJump ? "5 3" : undefined}
                        markerEnd={marker}
                      />
                    );
                  })}

                {/* Lines from Query Q to returned Top-K */}
                {searchResult?.results.map((nb) => {
                  const pt = pointMap.get(nb.id);
                  if (!pt) return null;
                  return (
                    <line
                      key={`q-res-${nb.id}`}
                      x1={toSvgX(queryX)}
                      y1={toSvgY(queryY)}
                      x2={toSvgX(pt.x)}
                      y2={toSvgY(pt.y)}
                      stroke="rgba(52, 211, 153, 0.55)"
                      strokeWidth="1.25"
                      strokeDasharray="3 3"
                    />
                  );
                })}

                {/* Vector Nodes */}
                {dataset.points.map((pt) => {
                  const sx = toSvgX(pt.x);
                  const sy = toSvgY(pt.y);
                  const isEntry = searchResult?.entry_point_id === pt.id;
                  const isReturned = returnedSet.has(pt.id);
                  const isGroundTruth = groundTruthSet.has(pt.id);
                  const isMissedGt = isGroundTruth && !isReturned;
                  const isVisited = visitedSet.has(pt.id);
                  const matches = matchingSet.has(pt.id);
                  const nodeLvl = searchResult?.node_layers[pt.id] ?? 0;

                  const baseRadius = isReturned ? 6.2 : nodeLvl === 2 ? 5.4 : nodeLvl === 1 ? 4.4 : 3.6;
                  const fillOpacity = filterActive && !matches ? 0.22 : isReturned ? 1 : 0.9;

                  return (
                    <g
                      key={pt.id}
                      className="svg-node"
                      onMouseEnter={() => setHoveredPoint(pt)}
                      onMouseLeave={() => setHoveredPoint(null)}
                      onClick={(e) => {
                        e.stopPropagation();
                        onMoveQuery(pt.x, pt.y);
                      }}
                    >
                      {/* Missed Ground Truth Alert Ring (e.g. under Naive Post-Filter!) */}
                      {isMissedGt && (
                        <circle
                          cx={sx}
                          cy={sy}
                          r={11.5}
                          fill="rgba(251, 113, 133, 0.14)"
                          stroke="#fb7185"
                          strokeWidth="1.6"
                          strokeDasharray="3 2"
                        />
                      )}

                      {/* Top-K Returned Emerald Ring */}
                      {isReturned && (
                        <circle
                          cx={sx}
                          cy={sy}
                          r={10.5}
                          fill="rgba(52, 211, 153, 0.18)"
                          stroke="#34d399"
                          strokeWidth="1.8"
                        />
                      )}

                      {/* Entry Point Diamond */}
                      {isEntry && (
                        <polygon
                          points={`${sx},${sy - 11} ${sx + 11},${sy} ${sx},${sy + 11} ${sx - 11},${sy}`}
                          fill="none"
                          stroke="#a78bfa"
                          strokeWidth="1.8"
                        />
                      )}

                      {/* Visited Beam Halo */}
                      {showBeam && isVisited && !isReturned && !isMissedGt && (
                        <circle
                          cx={sx}
                          cy={sy}
                          r={baseRadius + 2.6}
                          fill="none"
                          stroke="rgba(34, 211, 238, 0.45)"
                          strokeWidth="1.1"
                        />
                      )}

                      {/* Core Node Circle */}
                      <circle
                        cx={sx}
                        cy={sy}
                        r={baseRadius}
                        fill={pt.cluster_color}
                        fillOpacity={fillOpacity}
                        stroke={
                          isReturned
                            ? "#ecfdf5"
                            : pt.verified && filterActive && matches
                            ? "#ffffff"
                            : "#050914"
                        }
                        strokeWidth={isReturned ? 1.5 : 1}
                      />

                      {isEntry && (
                        <text
                          x={sx}
                          y={sy - 14}
                          textAnchor="middle"
                          fill="#c4b5fd"
                          fontSize="9.5"
                          fontWeight="700"
                          className="mono"
                        >
                          EP (L2)
                        </text>
                      )}
                    </g>
                  );
                })}

                {/* Query Target Crosshair */}
                <g className="pointer-none">
                  <circle
                    cx={toSvgX(queryX)}
                    cy={toSvgY(queryY)}
                    r="13"
                    fill="rgba(34, 211, 238, 0.16)"
                    stroke="#22d3ee"
                    strokeWidth="1.8"
                  />
                  <line
                    x1={toSvgX(queryX) - 18}
                    y1={toSvgY(queryY)}
                    x2={toSvgX(queryX) + 18}
                    y2={toSvgY(queryY)}
                    stroke="#22d3ee"
                    strokeWidth="1.4"
                  />
                  <line
                    x1={toSvgX(queryX)}
                    y1={toSvgY(queryY) - 18}
                    x2={toSvgX(queryX)}
                    y2={toSvgY(queryY) + 18}
                    stroke="#22d3ee"
                    strokeWidth="1.4"
                  />
                  <circle cx={toSvgX(queryX)} cy={toSvgY(queryY)} r="3.2" fill="#f8fafc" />
                  <rect
                    x={toSvgX(queryX) + 10}
                    y={toSvgY(queryY) - 22}
                    width="34"
                    height="15"
                    rx="4"
                    fill="#082f49"
                    stroke="#22d3ee"
                    strokeWidth="1"
                  />
                  <text
                    x={toSvgX(queryX) + 27}
                    y={toSvgY(queryY) - 11.5}
                    textAnchor="middle"
                    fill="#e0f2fe"
                    fontSize="9.5"
                    fontWeight="700"
                    className="mono"
                  >
                    Q
                  </text>
                </g>
              </svg>
            </div>

            {/* Canvas Legend & Hover Inspector Bar */}
            <div className="canvas-footer">
              <div className="legend-row">
                <span className="legend-item">
                  <span className="dot dot-violet" /> L2 Express Hub
                </span>
                <span className="legend-item">
                  <span className="dot dot-amber" /> L1 Highway
                </span>
                <span className="legend-item">
                  <span className="dot dot-cyan" /> L0 Beam Hop
                </span>
                <span className="legend-item">
                  <span className="dot dot-emerald" /> Top-K Hit
                </span>
                <span className="legend-item">
                  <span className="dot dot-rose" /> Missed Truth
                </span>
              </div>
              <div className="hover-readout mono">
                {hoveredPoint ? (
                  <>
                    <span className="text-cyan">{hoveredPoint.id}</span> ·{" "}
                    <span className="text-primary">{hoveredPoint.title}</span> ·{" "}
                    <span className="text-secondary">
                      {hoveredPoint.category} · {hoveredPoint.year} · {hoveredPoint.latency_tier} ·{" "}
                      {hoveredPoint.verified ? "verified" : "unverified"} · L
                      {searchResult?.node_layers[hoveredPoint.id] ?? 0}
                    </span>
                  </>
                ) : (
                  <span className="text-muted">
                    Hover any node to inspect vector metadata · Click canvas to run live HNSW search
                  </span>
                )}
              </div>
            </div>
          </section>

          {/* 4 Live KPI Cards */}
          <div className="kpi-grid-4">
            <div className="kpi-card">
              <div className="kpi-label">
                <CheckCircle2 size={13} className={recallTone} />
                <span>Recall@{topK}</span>
              </div>
              <div className={`kpi-value mono ${recallTone}`}>
                {searchResult ? `${searchResult.metrics.recall_pct.toFixed(1)}%` : "—"}
              </div>
              <div className="kpi-sub">
                {searchResult
                  ? `${searchResult.metrics.returned_count}/${searchResult.metrics.ground_truth_count} ground-truth matches`
                  : "vs brute-force exact"}
              </div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">
                <Zap size={13} className="text-cyan" />
                <span>Distance Ops</span>
              </div>
              <div className="kpi-value mono text-cyan">
                {searchResult
                  ? `${searchResult.metrics.distance_ops}/${searchResult.metrics.brute_force_ops}`
                  : "—"}
              </div>
              <div className="kpi-sub">
                {searchResult
                  ? `${searchResult.metrics.ops_saved_pct.toFixed(1)}% ops saved vs scan`
                  : "exact evaluations"}
              </div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">
                <Layers size={13} className="text-violet" />
                <span>Graph Hops</span>
              </div>
              <div className="kpi-value mono text-violet">
                {searchResult ? searchResult.metrics.hops_count : "—"}
              </div>
              <div className="kpi-sub">
                {searchResult
                  ? `Layers ${searchResult.metrics.layers_traversed.join(" → ")}`
                  : "L2 → L1 → L0"}
              </div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">
                <Filter size={13} className="text-amber" />
                <span>Selectivity</span>
              </div>
              <div className="kpi-value mono text-amber">
                {searchResult ? `${searchResult.metrics.filter_selectivity_pct.toFixed(1)}%` : "100%"}
              </div>
              <div className="kpi-sub">
                {searchResult
                  ? `${searchResult.metrics.matched_corpus_count}/60 vectors pass filter`
                  : "unfiltered corpus"}
              </div>
            </div>
          </div>

          {/* Live Post-Filter vs Filter-Aware Delta Banner */}
          {searchResult?.filter_comparison && (
            <section
              className={`panel comparison-banner ${
                filterMode === "post_filter" && searchResult.filter_comparison.recall_lift_pct > 0
                  ? "banner-alert"
                  : "banner-success"
              }`}
            >
              <div className="banner-main">
                <div className="banner-title-row">
                  {filterMode === "post_filter" && searchResult.filter_comparison.recall_lift_pct > 0 ? (
                    <AlertTriangle size={16} className="text-rose shrink-0" />
                  ) : (
                    <ShieldCheck size={16} className="text-emerald shrink-0" />
                  )}
                  <span className="font-semibold">
                    Filtered HNSW Diagnostic: Naive Post-Filter vs Filter-Aware (ACORN)
                  </span>
                </div>
                <p className="banner-desc">{searchResult.filter_comparison.summary}</p>
                <div className="banner-metrics mono">
                  <span className="badge-rose">
                    Post-Filter: {(searchResult.filter_comparison.post_filter_recall * 100).toFixed(0)}% (
                    {searchResult.filter_comparison.post_filter_returned}/{topK})
                  </span>
                  <span className="badge-emerald">
                    Filter-Aware HNSW:{" "}
                    {(searchResult.filter_comparison.filter_aware_recall * 100).toFixed(0)}% (
                    {searchResult.filter_comparison.filter_aware_returned}/{topK})
                  </span>
                  {searchResult.filter_comparison.recall_lift_pct > 0 && (
                    <span className="badge-cyan">
                      +{searchResult.filter_comparison.recall_lift_pct.toFixed(1)} pp Recall Lift
                    </span>
                  )}
                </div>
              </div>
              <button
                type="button"
                className="action-btn shrink-0"
                onClick={() =>
                  onChangeFilterMode(filterMode === "post_filter" ? "filter_aware" : "post_filter")
                }
              >
                Switch to {filterMode === "post_filter" ? "Filter-Aware HNSW" : "Naive Post-Filter"}
              </button>
            </section>
          )}
        </div>

        {/* Right: Controls, Hop Trace & Top-K Table */}
        <div className="explorer-right">
          {/* Index & Filter Controls */}
          <section className="panel controls-panel">
            <div className="panel-header">
              <h2 className="panel-title">
                <Sliders size={15} className="text-cyan inline-icon" />
                HNSW &amp; Filter Controls
              </h2>
              {loading && <span className="status-pill mono">Computing…</span>}
            </div>

            <div className="control-group">
              <div className="control-label-row">
                <label className="control-label">Graph Degree (M)</label>
                <span className="mono text-cyan text-xs">M={m} · M_max0={m * 2}</span>
              </div>
              <div className="segmented-row">
                {[4, 8, 12, 16].map((val) => (
                  <button
                    key={val}
                    type="button"
                    className={`seg-btn mono ${m === val ? "active" : ""}`}
                    onClick={() => onChangeM(val)}
                  >
                    M={val}
                  </button>
                ))}
              </div>
            </div>

            <div className="control-group">
              <div className="control-label-row">
                <label className="control-label" htmlFor="ef-search-slider">
                  Beam Width (ef_search)
                </label>
                <span className="mono text-cyan text-xs">ef = {efSearch}</span>
              </div>
              <input
                id="ef-search-slider"
                type="range"
                min={4}
                max={64}
                step={2}
                value={efSearch}
                onChange={(e) => onChangeEfSearch(Number(e.target.value))}
                className="range-slider"
              />
              <div className="slider-ticks mono">
                <span>4 (fast)</span>
                <span>16</span>
                <span>32</span>
                <span>64 (exhaustive)</span>
              </div>
            </div>

            <div className="control-group">
              <div className="control-label-row">
                <label className="control-label">Top-K Neighbors</label>
                <span className="mono text-cyan text-xs">k = {topK}</span>
              </div>
              <div className="segmented-row">
                {[3, 5, 8, 10].map((val) => (
                  <button
                    key={val}
                    type="button"
                    className={`seg-btn mono ${topK === val ? "active" : ""}`}
                    onClick={() => onChangeTopK(val)}
                  >
                    Top-{val}
                  </button>
                ))}
              </div>
            </div>

            <div className="divider" />

            <div className="control-group">
              <div className="control-label-row">
                <label className="control-label">Payload Filter Strategy</label>
              </div>
              <div className="segmented-row">
                <button
                  type="button"
                  className={`seg-btn ${filterMode === "none" ? "active" : ""}`}
                  onClick={() => onChangeFilterMode("none")}
                >
                  No Filter
                </button>
                <button
                  type="button"
                  className={`seg-btn ${filterMode === "post_filter" ? "active-rose" : ""}`}
                  onClick={() => onChangeFilterMode("post_filter")}
                >
                  Naive Post-Filter
                </button>
                <button
                  type="button"
                  className={`seg-btn ${filterMode === "filter_aware" ? "active-emerald" : ""}`}
                  onClick={() => onChangeFilterMode("filter_aware")}
                >
                  Filter-Aware
                </button>
              </div>
            </div>

            {filterMode !== "none" && (
              <div className="filter-predicate-grid">
                <div className="field-block">
                  <label className="field-label" htmlFor="filter-category">
                    Cluster Category
                  </label>
                  <select
                    id="filter-category"
                    className="select-input"
                    value={payloadFilter.category ?? ""}
                    onChange={(e) =>
                      onChangePayloadFilter({
                        ...payloadFilter,
                        category: e.target.value || null,
                      })
                    }
                  >
                    <option value="">All Categories</option>
                    {dataset.filter_options.categories.map((cat) => (
                      <option key={cat} value={cat}>
                        {cat}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="field-block">
                  <label className="field-label" htmlFor="filter-tier">
                    Latency Tier
                  </label>
                  <select
                    id="filter-tier"
                    className="select-input"
                    value={payloadFilter.latency_tier ?? ""}
                    onChange={(e) =>
                      onChangePayloadFilter({
                        ...payloadFilter,
                        latency_tier: e.target.value || null,
                      })
                    }
                  >
                    <option value="">Any Tier</option>
                    {dataset.filter_options.latency_tiers.map((tier) => (
                      <option key={tier} value={tier}>
                        {tier}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="field-block">
                  <label className="field-label" htmlFor="filter-year">
                    Min Year
                  </label>
                  <select
                    id="filter-year"
                    className="select-input"
                    value={payloadFilter.min_year ?? ""}
                    onChange={(e) =>
                      onChangePayloadFilter({
                        ...payloadFilter,
                        min_year: e.target.value ? Number(e.target.value) : null,
                      })
                    }
                  >
                    <option value="">Any Year</option>
                    {dataset.filter_options.years.map((yr) => (
                      <option key={yr} value={yr}>
                        &ge; {yr}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="field-block checkbox-block">
                  <label className="checkbox-label">
                    <input
                      type="checkbox"
                      checked={payloadFilter.verified_only}
                      onChange={(e) =>
                        onChangePayloadFilter({
                          ...payloadFilter,
                          verified_only: e.target.checked,
                        })
                      }
                    />
                    <span>verified == true</span>
                  </label>
                </div>
              </div>
            )}
          </section>

          {/* Ordered Hop-by-Hop Traversal Trace */}
          <section className="panel trace-panel">
            <div className="panel-header">
              <h2 className="panel-title">
                <Activity size={15} className="text-violet inline-icon" />
                Ordered Hop-by-Hop Trace
              </h2>
              <span className="mono text-xs text-muted">
                {searchResult ? `${searchResult.hop_trace.length} steps` : "0 steps"}
              </span>
            </div>
            <div className="trace-list">
              {(searchResult?.hop_trace ?? []).map((hop) => (
                <div key={hop.step} className="trace-row">
                  <span className="trace-step mono">#{hop.step}</span>
                  <span className={`layer-pill layer-${hop.layer} mono`}>L{hop.layer}</span>
                  <span className="trace-edge mono">
                    {hop.from_id ? `${hop.from_id} → ${hop.to_id}` : `start @ ${hop.to_id}`}
                  </span>
                  <span className={`action-tag action-${hop.action} mono`}>
                    {actionLabel(hop.action)}
                  </span>
                  <span className="trace-dist mono">d={hop.distance.toFixed(1)}</span>
                </div>
              ))}
            </div>
          </section>
        </div>
      </div>

      {/* Top-K Retrieved Neighbors Table */}
      <section className="panel">
        <div className="panel-header wrap-header">
          <div>
            <h2 className="panel-title">Top-{topK} Retrieved Neighbors</h2>
            <p className="panel-subtitle">
              Ranked by Euclidean distance in index space vs exact brute-force ground truth
            </p>
          </div>
          <span className="mono text-xs text-secondary">
            Returned {searchResult?.results.length ?? 0} of {topK} requested
          </span>
        </div>

        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Vector ID</th>
                <th>Document / Embedding Title</th>
                <th>Cluster</th>
                <th>Metadata</th>
                <th className="num-col">Distance</th>
                <th className="num-col">Similarity</th>
                <th>Truth Match</th>
              </tr>
            </thead>
            <tbody>
              {searchResult && searchResult.results.length > 0 ? (
                searchResult.results.map((item) => (
                  <tr key={item.id}>
                    <td className="mono num-col">#{item.rank}</td>
                    <td className="mono text-cyan nowrap">{item.id}</td>
                    <td className="font-medium text-primary">{item.title}</td>
                    <td className="nowrap">
                      <span className="cluster-pill" style={{ borderColor: item.cluster_color }}>
                        <span className="dot" style={{ background: item.cluster_color }} />
                        {item.category}
                      </span>
                    </td>
                    <td className="mono text-xs text-secondary nowrap">
                      {item.year} · {item.latency_tier} · {item.verified ? "verified" : "std"}
                    </td>
                    <td className="mono num-col">{item.distance.toFixed(2)}</td>
                    <td className="mono num-col text-emerald">{(item.similarity * 100).toFixed(1)}%</td>
                    <td className="nowrap">
                      {item.is_ground_truth ? (
                        <span className="badge-emerald mono">EXACT HIT</span>
                      ) : (
                        <span className="badge-amber mono">APPROX</span>
                      )}
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={8} className="empty-table-cell">
                    <AlertTriangle size={15} className="text-rose inline-icon" />
                    Zero results survived naive post-filtering! Switch to{" "}
                    <button
                      type="button"
                      className="inline-link-btn"
                      onClick={() => onChangeFilterMode("filter_aware")}
                    >
                      Filter-Aware HNSW
                    </button>{" "}
                    to recover full Recall@{topK}.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
