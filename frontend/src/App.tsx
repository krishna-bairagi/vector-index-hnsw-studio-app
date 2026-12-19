import React, { useCallback, useEffect, useState } from "react";
import { Cpu, GitBranch, Layers, TrendingUp } from "lucide-react";
import {
  fetchDataset,
  fetchHealth,
  runHnswSearch,
  runParetoSweep,
  runQuantizationBenchmark,
} from "./api";
import { HnswExplorerTab } from "./components/HnswExplorerTab";
import { ParetoFrontierTab } from "./components/ParetoFrontierTab";
import { QuantizationLabTab } from "./components/QuantizationLabTab";
import type {
  DatasetResponse,
  FilterMode,
  HNSWSearchResponse,
  ParetoSweepResponse,
  PayloadFilter,
  PresetQuery,
  QuantizationBenchmarkResponse,
} from "./types";

type ActiveTab = "hnsw" | "quant" | "pareto";

const DEFAULT_FILTER: PayloadFilter = {
  category: "Voice & Audio",
  verified_only: true,
  min_year: null,
  latency_tier: null,
};

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("hnsw");
  const [engineStatus, setEngineStatus] = useState<string>("Connecting…");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Tab 1: HNSW Explorer state
  const [dataset, setDataset] = useState<DatasetResponse | null>(null);
  const [hnswResult, setHnswResult] = useState<HNSWSearchResponse | null>(null);
  const [hnswLoading, setHnswLoading] = useState(false);
  const [queryX, setQueryX] = useState<number>(47.0);
  const [queryY, setQueryY] = useState<number>(36.0);
  const [m, setM] = useState<number>(8);
  const [efSearch, setEfSearch] = useState<number>(16);
  const [topK, setTopK] = useState<number>(5);
  const [filterMode, setFilterMode] = useState<FilterMode>("filter_aware");
  const [payloadFilter, setPayloadFilter] = useState<PayloadFilter>(DEFAULT_FILTER);
  const [activePresetId, setActivePresetId] = useState<string | null>("filter-aware-recovery");

  // Tab 2: Quantization Lab state
  const [quantResult, setQuantResult] = useState<QuantizationBenchmarkResponse | null>(null);
  const [quantLoading, setQuantLoading] = useState(false);
  const [quantDim, setQuantDim] = useState<number>(1536);
  const [quantNumVectors, setQuantNumVectors] = useState<number>(10_000_000);
  const [quantOversampling, setQuantOversampling] = useState<number>(4);
  const [quantTopK, setQuantTopK] = useState<number>(10);

  // Tab 3: Pareto Frontier state
  const [paretoResult, setParetoResult] = useState<ParetoSweepResponse | null>(null);
  const [paretoLoading, setParetoLoading] = useState(false);
  const [paretoTopK, setParetoTopK] = useState<number>(10);
  const [paretoDim, setParetoDim] = useState<number>(1536);

  // Initial health & dataset load
  useEffect(() => {
    let cancelled = false;
    Promise.all([fetchHealth(), fetchDataset()])
      .then(([health, ds]) => {
        if (cancelled) return;
        setEngineStatus(`${health.engine} · live`);
        setDataset(ds);
      })
      .catch((err: Error) => {
        if (!cancelled) {
          setErrorMsg(err.message);
          setEngineStatus("API offline");
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Re-run real HNSW search whenever parameters change
  useEffect(() => {
    let cancelled = false;
    setHnswLoading(true);
    runHnswSearch({
      query_x: queryX,
      query_y: queryY,
      m,
      ef_construction: 32,
      ef_search: efSearch,
      top_k: topK,
      filter_mode: filterMode,
      payload_filter: payloadFilter,
    })
      .then((res) => {
        if (!cancelled) {
          setHnswResult(res);
          setErrorMsg(null);
        }
      })
      .catch((err: Error) => {
        if (!cancelled) setErrorMsg(err.message);
      })
      .finally(() => {
        if (!cancelled) setHnswLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [queryX, queryY, m, efSearch, topK, filterMode, payloadFilter]);

  // Re-run real Quantization benchmark whenever parameters change
  useEffect(() => {
    let cancelled = false;
    setQuantLoading(true);
    runQuantizationBenchmark({
      dimension: quantDim,
      num_vectors: quantNumVectors,
      oversampling: quantOversampling,
      top_k: quantTopK,
    })
      .then((res) => {
        if (!cancelled) setQuantResult(res);
      })
      .catch((err: Error) => {
        if (!cancelled) setErrorMsg(err.message);
      })
      .finally(() => {
        if (!cancelled) setQuantLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [quantDim, quantNumVectors, quantOversampling, quantTopK]);

  // Re-run real Pareto sweep whenever parameters change
  useEffect(() => {
    let cancelled = false;
    setParetoLoading(true);
    runParetoSweep({ top_k: paretoTopK, dimension: paretoDim })
      .then((res) => {
        if (!cancelled) setParetoResult(res);
      })
      .catch((err: Error) => {
        if (!cancelled) setErrorMsg(err.message);
      })
      .finally(() => {
        if (!cancelled) setParetoLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [paretoTopK, paretoDim]);

  const handleSelectPreset = useCallback((preset: PresetQuery) => {
    setActivePresetId(preset.id);
    setQueryX(preset.query_x);
    setQueryY(preset.query_y);
    setM(preset.m);
    setEfSearch(preset.ef_search);
    setTopK(preset.top_k);
    setFilterMode(preset.filter_mode);
    setPayloadFilter({
      category: preset.payload_filter.category ?? null,
      verified_only: Boolean(preset.payload_filter.verified_only),
      min_year: preset.payload_filter.min_year ?? null,
      latency_tier: preset.payload_filter.latency_tier ?? null,
    });
  }, []);

  const handleMoveQuery = useCallback((qx: number, qy: number) => {
    setActivePresetId(null);
    setQueryX(qx);
    setQueryY(qy);
  }, []);

  const handleFilterModeChange = useCallback((mode: FilterMode) => {
    setActivePresetId(null);
    setFilterMode(mode);
    if (
      mode !== "none" &&
      !payloadFilter.category &&
      !payloadFilter.verified_only &&
      payloadFilter.min_year === null &&
      !payloadFilter.latency_tier
    ) {
      setPayloadFilter(DEFAULT_FILTER);
    }
  }, [payloadFilter]);

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="header-inner">
          <div className="brand-block">
            <div className="brand-icon" aria-hidden="true">
              <Layers size={20} />
            </div>
            <div>
              <div className="brand-title-row">
                <h1 className="brand-title">VectorLab AI</h1>
                <span className="version-tag mono">v1.0</span>
              </div>
              <p className="brand-subtitle">
                Interactive HNSW Graph Traversal, Vector Quantization &amp; Filtered Search Studio
              </p>
            </div>
          </div>

          <div className="header-right">
            <span className="engine-badge mono">
              <span className="pulse-dot" />
              {engineStatus}
            </span>
          </div>
        </div>

        <nav className="tab-nav" aria-label="Studio Modules">
          <button
            type="button"
            className={`tab-btn ${activeTab === "hnsw" ? "active" : ""}`}
            onClick={() => setActiveTab("hnsw")}
          >
            <GitBranch size={15} />
            <span>HNSW Graph Explorer</span>
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "quant" ? "active" : ""}`}
            onClick={() => setActiveTab("quant")}
          >
            <Cpu size={15} />
            <span>Scalar &amp; Binary Quantization</span>
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "pareto" ? "active" : ""}`}
            onClick={() => setActiveTab("pareto")}
          >
            <TrendingUp size={15} />
            <span>Recall vs Latency Pareto</span>
          </button>
        </nav>
      </header>

      <main className="main-container">
        {errorMsg && (
          <div className="error-banner mono" role="alert">
            Engine error: {errorMsg}
          </div>
        )}

        {activeTab === "hnsw" && dataset && (
          <HnswExplorerTab
            dataset={dataset}
            searchResult={hnswResult}
            loading={hnswLoading}
            queryX={queryX}
            queryY={queryY}
            m={m}
            efSearch={efSearch}
            topK={topK}
            filterMode={filterMode}
            payloadFilter={payloadFilter}
            activePresetId={activePresetId}
            onSelectPreset={handleSelectPreset}
            onMoveQuery={handleMoveQuery}
            onChangeM={(val) => {
              setActivePresetId(null);
              setM(val);
            }}
            onChangeEfSearch={(val) => {
              setActivePresetId(null);
              setEfSearch(val);
            }}
            onChangeTopK={(val) => {
              setActivePresetId(null);
              setTopK(val);
            }}
            onChangeFilterMode={handleFilterModeChange}
            onChangePayloadFilter={(pf) => {
              setActivePresetId(null);
              setPayloadFilter(pf);
            }}
          />
        )}

        {activeTab === "hnsw" && !dataset && (
          <div className="loading-card mono">Initializing 3-layer HNSW vector graph…</div>
        )}

        {activeTab === "quant" && (
          <QuantizationLabTab
            result={quantResult}
            loading={quantLoading}
            dimension={quantDim}
            numVectors={quantNumVectors}
            oversampling={quantOversampling}
            topK={quantTopK}
            onChangeDimension={setQuantDim}
            onChangeNumVectors={setQuantNumVectors}
            onChangeOversampling={setQuantOversampling}
            onChangeTopK={setQuantTopK}
          />
        )}

        {activeTab === "pareto" && (
          <ParetoFrontierTab
            result={paretoResult}
            loading={paretoLoading}
            topK={paretoTopK}
            dimension={paretoDim}
            onChangeTopK={setParetoTopK}
            onChangeDimension={setParetoDim}
          />
        )}
      </main>

      <footer className="app-footer">
        <div className="footer-inner">
          <span>
            <strong>VectorLab AI</strong> · Pure-Python Multi-Layer HNSW, ACORN Filter-Aware Retrieval &amp;
            1-Bit Binary Quantization Lab
          </span>
          <span className="mono text-muted">Built by Krishna Bairagi · FastAPI + React + SVG</span>
        </div>
      </footer>
    </div>
  );
}
