import React, { useEffect, useMemo, useState } from "react";
import { Award, CheckCircle2, Gauge, Sliders, TrendingUp, Zap } from "lucide-react";
import type { ParetoPoint, ParetoSweepResponse } from "../types";

interface ParetoFrontierTabProps {
  result: ParetoSweepResponse | null;
  loading: boolean;
  topK: number;
  dimension: number;
  onChangeTopK: (k: number) => void;
  onChangeDimension: (d: number) => void;
}

const CHART_W = 720;
const CHART_H = 380;
const M_LEFT = 58;
const M_RIGHT = 26;
const M_TOP = 38;
const M_BOTTOM = 46;

const M_COLORS: Record<number, string> = {
  4: "#fbbf24",
  8: "#22d3ee",
  16: "#a78bfa",
};

export const ParetoFrontierTab: React.FC<ParetoFrontierTabProps> = ({
  result,
  loading,
  topK,
  dimension,
  onChangeTopK,
  onChangeDimension,
}) => {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [highlightM, setHighlightM] = useState<number | "all">("all");

  useEffect(() => {
    if (result && (!selectedId || !result.points.some((p) => p.id === selectedId))) {
      setSelectedId(result.recommended_sla_point.id);
    }
  }, [result, selectedId]);

  const selectedPoint: ParetoPoint | null = useMemo(() => {
    if (!result) return null;
    return (
      result.points.find((p) => p.id === selectedId) ?? result.recommended_sla_point
    );
  }, [result, selectedId]);

  const { maxLatency, minRecall } = useMemo(() => {
    if (!result || result.points.length === 0) {
      return { maxLatency: 24, minRecall: 30 };
    }
    const maxLat = Math.max(...result.points.map((p) => p.p95_latency_ms));
    const minRec = Math.min(...result.points.map((p) => p.recall_at_k * 100));
    return {
      maxLatency: Math.ceil((maxLat + 1.5) / 2) * 2,
      minRecall: Math.max(0, Math.floor((minRec - 6) / 10) * 10),
    };
  }, [result]);

  const toX = (latency: number) =>
    M_LEFT + (latency / maxLatency) * (CHART_W - M_LEFT - M_RIGHT);

  const toY = (recallPct: number) => {
    const maxRec = 102;
    const ratio = (recallPct - minRecall) / Math.max(1, maxRec - minRecall);
    return CHART_H - M_BOTTOM - ratio * (CHART_H - M_TOP - M_BOTTOM);
  };

  const paretoPolyline = useMemo(() => {
    if (!result) return "";
    const map = new Map(result.points.map((p) => [p.id, p]));
    return result.pareto_frontier_ids
      .map((id) => map.get(id))
      .filter((p): p is ParetoPoint => Boolean(p))
      .map((p) => `${toX(p.p95_latency_ms).toFixed(1)},${toY(p.recall_at_k * 100).toFixed(1)}`)
      .join(" ");
  }, [result, maxLatency, minRecall]);

  const yTicks = useMemo(() => {
    const ticks: number[] = [];
    for (let v = minRecall; v <= 100; v += 10) {
      if (v >= minRecall) ticks.push(v);
    }
    if (!ticks.includes(100)) ticks.push(100);
    return ticks;
  }, [minRecall]);

  const xTicks = useMemo(() => {
    const step = maxLatency <= 16 ? 2 : 4;
    const ticks: number[] = [];
    for (let v = 0; v <= maxLatency; v += step) {
      ticks.push(v);
    }
    return ticks;
  }, [maxLatency]);

  return (
    <div className="tab-stack">
      {/* Controls Bar */}
      <section className="panel quant-controls-panel">
        <div className="panel-header wrap-header">
          <div>
            <h2 className="panel-title">
              <TrendingUp size={16} className="text-emerald inline-icon" />
              ef_search × M Recall / Latency Pareto Sweep
            </h2>
            <p className="panel-subtitle">
              Real HNSW sweep across M ∈ &#123;4, 8, 16&#125; and ef_search ∈ &#123;4, 8, 16, 32, 64, 128&#125; over{" "}
              {result?.query_count ?? 24} benchmark queries
            </p>
          </div>
          {loading && <span className="status-pill mono">Sweeping…</span>}
        </div>

        <div className="pareto-controls-grid">
          <div className="control-group">
            <label className="control-label">Recall Target K</label>
            <div className="segmented-row">
              {[5, 10].map((k) => (
                <button
                  key={k}
                  type="button"
                  className={`seg-btn mono ${topK === k ? "active" : ""}`}
                  onClick={() => onChangeTopK(k)}
                >
                  Recall@{k}
                </button>
              ))}
            </div>
          </div>

          <div className="control-group">
            <label className="control-label">Vector Dimension Model</label>
            <div className="segmented-row">
              {[384, 768, 1536, 3072].map((d) => (
                <button
                  key={d}
                  type="button"
                  className={`seg-btn mono ${dimension === d ? "active" : ""}`}
                  onClick={() => onChangeDimension(d)}
                >
                  {d}d
                </button>
              ))}
            </div>
          </div>

          <div className="control-group">
            <label className="control-label">Highlight Graph Degree</label>
            <div className="segmented-row">
              {(["all", 4, 8, 16] as const).map((val) => (
                <button
                  key={String(val)}
                  type="button"
                  className={`seg-btn mono ${highlightM === val ? "active" : ""}`}
                  onClick={() => setHighlightM(val)}
                >
                  {val === "all" ? "All M" : `M=${val}`}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Chart + Operating Point Inspector */}
      <div className="pareto-main-grid">
        <section className="panel">
          <div className="panel-header wrap-header">
            <div>
              <h2 className="panel-title">Recall@{topK} vs P95 Query Latency (ms)</h2>
              <p className="panel-subtitle">Click any operating point on the curve to inspect exact telemetry</p>
            </div>
            <div className="legend-row">
              <span className="legend-item">
                <span className="dot dot-amber" /> M=4
              </span>
              <span className="legend-item">
                <span className="dot dot-cyan" /> M=8
              </span>
              <span className="legend-item">
                <span className="dot dot-violet" /> M=16
              </span>
              <span className="legend-item">
                <span className="dot dot-emerald" /> Pareto Frontier
              </span>
            </div>
          </div>

          <div className="svg-stage">
            <svg
              viewBox={`0 0 ${CHART_W} ${CHART_H}`}
              className="pareto-svg"
              role="img"
              aria-label="Recall vs Latency Pareto Frontier Chart"
            >
              {/* Grid lines */}
              {yTicks.map((val) => (
                <g key={`yt-${val}`}>
                  <line
                    x1={M_LEFT}
                    y1={toY(val)}
                    x2={CHART_W - M_RIGHT}
                    y2={toY(val)}
                    stroke="rgba(148,163,184,0.11)"
                    strokeWidth="1"
                  />
                  <text
                    x={M_LEFT - 10}
                    y={toY(val) + 3.5}
                    textAnchor="end"
                    fill="#94a3b8"
                    fontSize="10.5"
                    className="mono"
                  >
                    {val}%
                  </text>
                </g>
              ))}

              {xTicks.map((val) => (
                <g key={`xt-${val}`}>
                  <line
                    x1={toX(val)}
                    y1={M_TOP}
                    x2={toX(val)}
                    y2={CHART_H - M_BOTTOM}
                    stroke="rgba(148,163,184,0.09)"
                    strokeWidth="1"
                  />
                  <text
                    x={toX(val)}
                    y={CHART_H - M_BOTTOM + 18}
                    textAnchor="middle"
                    fill="#94a3b8"
                    fontSize="10.5"
                    className="mono"
                  >
                    {val}ms
                  </text>
                </g>
              ))}

              {/* Axis labels */}
              <text
                x={(M_LEFT + CHART_W - M_RIGHT) / 2}
                y={CHART_H - 8}
                textAnchor="middle"
                fill="#cbd5e1"
                fontSize="11"
                fontWeight="600"
              >
                P95 Search Latency (ms) — lower is faster
              </text>
              <text
                x="16"
                y={(M_TOP + CHART_H - M_BOTTOM) / 2}
                textAnchor="middle"
                fill="#cbd5e1"
                fontSize="11"
                fontWeight="600"
                transform={`rotate(-90 16 ${(M_TOP + CHART_H - M_BOTTOM) / 2})`}
              >
                Recall@{topK} (%)
              </text>

              {/* 95% Recall SLA Line */}
              <line
                x1={M_LEFT}
                y1={toY(95)}
                x2={CHART_W - M_RIGHT}
                y2={toY(95)}
                stroke="rgba(52, 211, 153, 0.45)"
                strokeDasharray="6 4"
                strokeWidth="1.2"
              />
              <text
                x={CHART_W - M_RIGHT - 6}
                y={toY(95) - 6}
                textAnchor="end"
                fill="#34d399"
                fontSize="10"
                className="mono"
              >
                95% Recall SLA
              </text>

              {/* Pareto Frontier Envelope */}
              {paretoPolyline && (
                <polyline
                  points={paretoPolyline}
                  fill="none"
                  stroke="#34d399"
                  strokeWidth="2.4"
                  strokeDasharray="5 3"
                  strokeOpacity="0.88"
                />
              )}

              {/* Curve per M */}
              {(result?.m_values ?? []).map((mVal) => {
                const pts = (result?.points ?? [])
                  .filter((p) => p.m === mVal)
                  .sort((a, b) => a.ef_search - b.ef_search);
                const d = pts
                  .map(
                    (p) =>
                      `${toX(p.p95_latency_ms).toFixed(1)},${toY(p.recall_at_k * 100).toFixed(1)}`
                  )
                  .join(" ");
                const dimmed = highlightM !== "all" && highlightM !== mVal;
                return (
                  <polyline
                    key={`curve-${mVal}`}
                    points={d}
                    fill="none"
                    stroke={M_COLORS[mVal] ?? "#22d3ee"}
                    strokeWidth={dimmed ? 1.2 : 2.1}
                    strokeOpacity={dimmed ? 0.2 : 0.85}
                  />
                );
              })}

              {/* Interactive Operating Points */}
              {(result?.points ?? []).map((pt) => {
                const cx = toX(pt.p95_latency_ms);
                const cy = toY(pt.recall_at_k * 100);
                const isSelected = selectedPoint?.id === pt.id;
                const isRec = result?.recommended_sla_point.id === pt.id;
                const dimmed = highlightM !== "all" && highlightM !== pt.m;
                const color = M_COLORS[pt.m] ?? "#22d3ee";

                return (
                  <g
                    key={pt.id}
                    className="svg-node"
                    onClick={() => setSelectedId(pt.id)}
                  >
                    {isSelected && (
                      <circle
                        cx={cx}
                        cy={cy}
                        r={12}
                        fill="rgba(34, 211, 238, 0.16)"
                        stroke="#f8fafc"
                        strokeWidth="1.6"
                      />
                    )}
                    {pt.is_pareto_optimal && !dimmed && (
                      <circle
                        cx={cx}
                        cy={cy}
                        r={7.5}
                        fill="none"
                        stroke="#34d399"
                        strokeWidth="1.5"
                      />
                    )}
                    <circle
                      cx={cx}
                      cy={cy}
                      r={isSelected ? 5.8 : 4.5}
                      fill={color}
                      fillOpacity={dimmed ? 0.2 : 1}
                      stroke="#050914"
                      strokeWidth="1.2"
                    />
                    {isRec && (
                      <g className="pointer-none">
                        <rect
                          x={cx + 10}
                          y={Math.max(6, cy - 26)}
                          width="150"
                          height="18"
                          rx="5"
                          fill="#052e22"
                          stroke="#34d399"
                          strokeWidth="1"
                        />
                        <text
                          x={cx + 18}
                          y={Math.max(18, cy - 14)}
                          fill="#34d399"
                          fontSize="9.8"
                          fontWeight="700"
                          className="mono"
                        >
                          SLA Best (M={pt.m}, ef={pt.ef_search})
                        </text>
                      </g>
                    )}
                  </g>
                );
              })}
            </svg>
          </div>
        </section>

        {/* Right: Selected Operating Point Inspector & Recommended SLA */}
        <div className="right-stack">
          <section className="panel inspector-panel">
            <div className="panel-header">
              <h2 className="panel-title">
                <Sliders size={15} className="text-cyan inline-icon" />
                Operating Point Inspector
              </h2>
              {selectedPoint?.is_pareto_optimal ? (
                <span className="badge-emerald mono">PARETO OPTIMAL</span>
              ) : (
                <span className="badge-amber mono">DOMINATED</span>
              )}
            </div>

            {selectedPoint && (
              <div className="inspector-body">
                <div className="inspector-hero mono">
                  <span>M = {selectedPoint.m}</span>
                  <span className="text-muted">·</span>
                  <span>ef_search = {selectedPoint.ef_search}</span>
                </div>

                <div className="inspector-metrics-grid">
                  <div className="mini-stat">
                    <span className="mini-stat-label">Recall@{topK}</span>
                    <span className="mini-stat-val mono text-emerald">
                      {(selectedPoint.recall_at_k * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="mini-stat">
                    <span className="mini-stat-label">P95 Latency</span>
                    <span className="mini-stat-val mono text-cyan">
                      {selectedPoint.p95_latency_ms.toFixed(2)} ms
                    </span>
                  </div>
                  <div className="mini-stat">
                    <span className="mini-stat-label">Throughput</span>
                    <span className="mini-stat-val mono text-violet">
                      {selectedPoint.qps_per_core} QPS/core
                    </span>
                  </div>
                  <div className="mini-stat">
                    <span className="mini-stat-label">Avg Dist Ops</span>
                    <span className="mini-stat-val mono text-primary">
                      {selectedPoint.avg_dist_ops.toFixed(1)} / {selectedPoint.brute_force_ops}
                    </span>
                  </div>
                  <div className="mini-stat">
                    <span className="mini-stat-label">Ops Saved</span>
                    <span className="mini-stat-val mono text-amber">
                      {selectedPoint.ops_saved_pct.toFixed(1)}%
                    </span>
                  </div>
                  <div className="mini-stat">
                    <span className="mini-stat-label">Graph RAM / 1M</span>
                    <span className="mini-stat-val mono text-secondary">
                      {selectedPoint.graph_ram_mb_per_1m.toFixed(0)} MB
                    </span>
                  </div>
                </div>
              </div>
            )}
          </section>

          {result && (
            <section className="panel sla-card">
              <div className="panel-header">
                <h2 className="panel-title">
                  <Award size={16} className="text-emerald inline-icon" />
                  Recommended &ge;95% SLA Config
                </h2>
              </div>
              <p className="sla-text">
                Best latency-recall knee on the Pareto frontier:{" "}
                <strong className="mono text-emerald">
                  M={result.recommended_sla_point.m}, ef_search={result.recommended_sla_point.ef_search}
                </strong>{" "}
                reaches{" "}
                <strong className="mono text-primary">
                  {(result.recommended_sla_point.recall_at_k * 100).toFixed(1)}% Recall@{topK}
                </strong>{" "}
                at{" "}
                <strong className="mono text-cyan">
                  {result.recommended_sla_point.p95_latency_ms.toFixed(2)} ms
                </strong>{" "}
                P95 ({result.recommended_sla_point.qps_per_core} QPS/core), saving{" "}
                <strong className="mono text-amber">
                  {result.recommended_sla_point.ops_saved_pct.toFixed(1)}%
                </strong>{" "}
                of brute-force distance evaluations.
              </p>
              <div className="sla-pills mono">
                <span className="badge-emerald">
                  <CheckCircle2 size={12} /> {result.summary.pareto_count}/{result.summary.total_configs} Pareto Points
                </span>
                <span className="badge-cyan">
                  <Zap size={12} /> Min P95 {result.summary.min_p95_latency_ms.toFixed(2)}ms
                </span>
                <span className="badge-violet">
                  <Gauge size={12} /> Peak {result.summary.max_recall_pct.toFixed(1)}%
                </span>
              </div>
            </section>
          )}
        </div>
      </div>

      {/* Full Sweep Matrix */}
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Full ef_search × M Sweep Telemetry</h2>
          <span className="mono text-xs text-muted">Click any row to highlight on Pareto chart</span>
        </div>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Config</th>
                <th className="num-col">M</th>
                <th className="num-col">ef_search</th>
                <th className="num-col">Recall@{topK}</th>
                <th className="num-col">Avg Dist Ops</th>
                <th className="num-col">Ops Saved</th>
                <th className="num-col">P95 Latency</th>
                <th className="num-col">QPS / Core</th>
                <th className="num-col">Graph RAM / 1M</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {(result?.points ?? []).map((pt) => {
                const isSel = selectedPoint?.id === pt.id;
                return (
                  <tr
                    key={pt.id}
                    className={`clickable-row ${isSel ? "row-selected" : ""}`}
                    onClick={() => setSelectedId(pt.id)}
                  >
                    <td className="mono text-cyan nowrap">{pt.id}</td>
                    <td className="mono num-col">{pt.m}</td>
                    <td className="mono num-col">{pt.ef_search}</td>
                    <td className="mono num-col text-emerald">{(pt.recall_at_k * 100).toFixed(1)}%</td>
                    <td className="mono num-col">{pt.avg_dist_ops.toFixed(1)}</td>
                    <td className="mono num-col text-amber">{pt.ops_saved_pct.toFixed(1)}%</td>
                    <td className="mono num-col">{pt.p95_latency_ms.toFixed(2)} ms</td>
                    <td className="mono num-col">{pt.qps_per_core}</td>
                    <td className="mono num-col">{pt.graph_ram_mb_per_1m.toFixed(0)} MB</td>
                    <td className="nowrap">
                      {pt.is_pareto_optimal ? (
                        <span className="badge-emerald mono">PARETO</span>
                      ) : (
                        <span className="badge-slate mono">DOMINATED</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
