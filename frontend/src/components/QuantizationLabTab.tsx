import React, { useState } from "react";
import {
  Check,
  Copy,
  Cpu,
  Database,
  Gauge,
  HardDrive,
  Layers,
  Sparkles,
  TrendingDown,
} from "lucide-react";
import type { QuantizationBenchmarkResponse } from "../types";

interface QuantizationLabTabProps {
  result: QuantizationBenchmarkResponse | null;
  loading: boolean;
  dimension: number;
  numVectors: number;
  oversampling: number;
  topK: number;
  onChangeDimension: (d: number) => void;
  onChangeNumVectors: (n: number) => void;
  onChangeOversampling: (o: number) => void;
  onChangeTopK: (k: number) => void;
}

const CORPUS_OPTIONS = [
  { label: "1M", value: 1_000_000 },
  { label: "10M", value: 10_000_000 },
  { label: "50M", value: 50_000_000 },
  { label: "100M", value: 100_000_000 },
];

function formatNumber(n: number): string {
  return n.toLocaleString("en-US");
}

function formatGb(gb: number): string {
  if (gb >= 1000) return `${(gb / 1024).toFixed(2)} TB`;
  return `${gb.toFixed(2)} GB`;
}

function methodAccent(id: string): string {
  switch (id) {
    case "fp32":
      return "accent-slate";
    case "int8_sq":
      return "accent-amber";
    case "binary_bq":
      return "accent-cyan";
    case "bq_rescore":
      return "accent-emerald";
    default:
      return "accent-cyan";
  }
}

export const QuantizationLabTab: React.FC<QuantizationLabTabProps> = ({
  result,
  loading,
  dimension,
  numVectors,
  oversampling,
  topK,
  onChangeDimension,
  onChangeNumVectors,
  onChangeOversampling,
  onChangeTopK,
}) => {
  const [copied, setCopied] = useState(false);

  const qdrantJson = result ? JSON.stringify(result.qdrant_config, null, 2) : "";

  const handleCopy = async () => {
    if (!qdrantJson) return;
    try {
      await navigator.clipboard.writeText(qdrantJson);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const maxTotalRam = result
    ? Math.max(...result.methods.map((m) => m.total_ram_gb), 1)
    : 1;

  return (
    <div className="tab-stack">
      {/* Parameter Control Strip */}
      <section className="panel quant-controls-panel">
        <div className="panel-header wrap-header">
          <div>
            <h2 className="panel-title">
              <Cpu size={16} className="text-violet inline-icon" />
              Vector Compression &amp; Oversampling Parameters
            </h2>
            <p className="panel-subtitle">
              Real pure-Python FP32 / INT8 SQ / 1-bit BQ + FP32 Rescore benchmark over{" "}
              {result?.benchmark_corpus_size ?? 200} L2-normalized {result?.benchmark_embedding_dim ?? 128}D vectors
              scaled to production cluster RAM
            </p>
          </div>
          {loading && <span className="status-pill mono">Benchmarking…</span>}
        </div>

        <div className="quant-controls-grid">
          <div className="control-group">
            <label className="control-label">Embedding Dimension (d)</label>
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
            <label className="control-label">Production Corpus Scale</label>
            <div className="segmented-row">
              {CORPUS_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  className={`seg-btn mono ${numVectors === opt.value ? "active" : ""}`}
                  onClick={() => onChangeNumVectors(opt.value)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="control-group">
            <label className="control-label">BQ Rescore Oversampling</label>
            <div className="segmented-row">
              {[1, 2, 4, 8].map((ov) => (
                <button
                  key={ov}
                  type="button"
                  className={`seg-btn mono ${oversampling === ov ? "active-emerald" : ""}`}
                  onClick={() => onChangeOversampling(ov)}
                >
                  {ov}×
                </button>
              ))}
            </div>
          </div>

          <div className="control-group">
            <label className="control-label">Evaluation Top-K</label>
            <div className="segmented-row">
              {[5, 10, 20].map((k) => (
                <button
                  key={k}
                  type="button"
                  className={`seg-btn mono ${topK === k ? "active" : ""}`}
                  onClick={() => onChangeTopK(k)}
                >
                  K={k}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* 4 Headline KPI Cards */}
      <div className="kpi-grid-4">
        <div className="kpi-card">
          <div className="kpi-label">
            <HardDrive size={13} className="text-secondary" />
            <span>FP32 Vector RAM</span>
          </div>
          <div className="kpi-value mono text-primary">
            {result ? formatGb(result.headline.fp32_vector_ram_gb) : "—"}
          </div>
          <div className="kpi-sub">
            {(numVectors / 1_000_000).toFixed(0)}M × {dimension}d × 4 bytes
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <Database size={13} className="text-cyan" />
            <span>1-bit BQ Vector RAM</span>
          </div>
          <div className="kpi-value mono text-cyan">
            {result ? formatGb(result.headline.bq_vector_ram_gb) : "—"}
          </div>
          <div className="kpi-sub">
            <span className="text-emerald font-semibold">32.0× smaller</span> · saves{" "}
            {result ? formatGb(result.headline.ram_saved_gb) : "—"}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <Sparkles size={13} className="text-emerald" />
            <span>BQ + {oversampling}× Rescore Recall@{topK}</span>
          </div>
          <div className="kpi-value mono text-emerald">
            {result ? `${result.headline.bq_rescore_recall_pct.toFixed(1)}%` : "—"}
          </div>
          <div className="kpi-sub">
            {result
              ? `+${result.headline.recall_recovery_pp.toFixed(1)} pp over raw 1-bit BQ`
              : "FP32 rescore on shortlist"}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <TrendingDown size={13} className="text-amber" />
            <span>Est. Monthly RAM Savings</span>
          </div>
          <div className="kpi-value mono text-amber">
            {result ? `$${formatNumber(result.headline.monthly_savings_usd)}/mo` : "—"}
          </div>
          <div className="kpi-sub">Memory-optimized node tier ($6.50/GB-mo)</div>
        </div>
      </div>

      {/* Main 2-Column Lab Layout */}
      <div className="two-col-grid">
        {/* Left: Measured Recall@K Comparison Cards */}
        <section className="panel">
          <div className="panel-header wrap-header">
            <div>
              <h2 className="panel-title">
                <Gauge size={16} className="text-emerald inline-icon" />
                Measured Recall@{topK} &amp; Compression Pipeline
              </h2>
              <p className="panel-subtitle">
                Exact bitwise Hamming + affine uint8 evaluation across {result?.benchmark_queries ?? 15} test queries
              </p>
            </div>
          </div>

          <div className="quant-method-list">
            {(result?.methods ?? []).map((method) => {
              const recallPct = method.recall_at_k * 100;
              return (
                <div key={method.id} className={`quant-card ${methodAccent(method.id)}`}>
                  <div className="quant-card-top">
                    <div>
                      <div className="quant-card-title">{method.name}</div>
                      <div className="quant-card-meta mono">
                        {method.bits_per_dim}-bit/dim · {method.compression_ratio.toFixed(1)}× RAM compression ·{" "}
                        {method.speedup_vs_fp32.toFixed(1)}× score speedup
                      </div>
                    </div>
                    <div className="quant-recall-badge mono">{recallPct.toFixed(1)}%</div>
                  </div>

                  <div className="progress-track">
                    <div
                      className={`progress-fill ${methodAccent(method.id)}`}
                      style={{ width: `${Math.min(100, Math.max(4, recallPct))}%` }}
                    />
                  </div>

                  <p className="quant-card-note">{method.notes}</p>
                </div>
              );
            })}
          </div>
        </section>

        {/* Right: RAM Footprint Bar Visualizer + Qdrant Config JSON */}
        <div className="right-stack">
          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">
                <Layers size={16} className="text-cyan inline-icon" />
                Cluster RAM Footprint (Vectors + HNSW Links)
              </h2>
            </div>

            <div className="ram-bars">
              {(result?.methods ?? []).slice(0, 3).map((method) => {
                const vecPct = (method.vector_ram_gb / maxTotalRam) * 100;
                const idxPct = (method.index_ram_gb / maxTotalRam) * 100;
                return (
                  <div key={method.id} className="ram-bar-row">
                    <div className="ram-bar-header">
                      <span className="font-medium text-primary">{method.short_label}</span>
                      <span className="mono text-xs text-secondary">
                        {formatGb(method.vector_ram_gb)} vec + {formatGb(method.index_ram_gb)} HNSW ={" "}
                        <strong className="text-primary">{formatGb(method.total_ram_gb)}</strong>
                      </span>
                    </div>
                    <div className="stacked-track">
                      <div
                        className={`stacked-vec ${methodAccent(method.id)}`}
                        style={{ width: `${Math.max(1.5, vecPct)}%` }}
                        title={`Vectors: ${formatGb(method.vector_ram_gb)}`}
                      />
                      <div
                        className="stacked-hnsw"
                        style={{ width: `${Math.max(1.2, idxPct)}%` }}
                        title={`HNSW Graph Links: ${formatGb(method.index_ram_gb)}`}
                      />
                    </div>
                  </div>
                );
              })}
              <div className="legend-row compact-legend">
                <span className="legend-item">
                  <span className="dot dot-cyan" /> Quantized Vector Payload
                </span>
                <span className="legend-item">
                  <span className="dot dot-violet" /> HNSW Graph Links (M=16)
                </span>
              </div>
            </div>
          </section>

          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Production Qdrant Collection Config</h2>
              <button type="button" className="copy-btn mono" onClick={handleCopy}>
                {copied ? <Check size={13} /> : <Copy size={13} />}
                <span>{copied ? "Copied" : "Copy JSON"}</span>
              </button>
            </div>
            <pre className="code-block mono">{qdrantJson}</pre>
          </section>
        </div>
      </div>

      {/* Detailed Comparison Table */}
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Quantization Architecture Matrix</h2>
        </div>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Quantization Pipeline</th>
                <th className="num-col">Bits / Dim</th>
                <th className="num-col">RAM Ratio</th>
                <th className="num-col">Recall@{topK}</th>
                <th className="num-col">Vector RAM</th>
                <th className="num-col">Total RAM</th>
                <th className="num-col">Score Latency</th>
                <th className="num-col">Est. RAM Cost</th>
              </tr>
            </thead>
            <tbody>
              {(result?.methods ?? []).map((m) => (
                <tr key={m.id}>
                  <td className="font-medium text-primary">{m.name}</td>
                  <td className="mono num-col">{m.bits_per_dim.toFixed(0)}b</td>
                  <td className="mono num-col text-cyan">{m.compression_ratio.toFixed(1)}×</td>
                  <td className="mono num-col text-emerald">{(m.recall_at_k * 100).toFixed(1)}%</td>
                  <td className="mono num-col">{formatGb(m.vector_ram_gb)}</td>
                  <td className="mono num-col">{formatGb(m.total_ram_gb)}</td>
                  <td className="mono num-col">{m.avg_score_ops_us.toFixed(2)} µs</td>
                  <td className="mono num-col text-amber">${formatNumber(m.monthly_ram_cost_usd)}/mo</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
