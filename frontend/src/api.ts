import type {
  DatasetResponse,
  HNSWSearchRequest,
  HNSWSearchResponse,
  ParetoSweepResponse,
  QuantizationBenchmarkRequest,
  QuantizationBenchmarkResponse,
} from "./types";

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
    },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text || res.statusText}`);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<{ status: string; app: string; engine: string; version: string }> {
  return requestJson("/api/health");
}

export function fetchDataset(): Promise<DatasetResponse> {
  return requestJson("/api/dataset");
}

export function runHnswSearch(payload: HNSWSearchRequest): Promise<HNSWSearchResponse> {
  return requestJson("/api/hnsw/search", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runQuantizationBenchmark(
  payload: QuantizationBenchmarkRequest
): Promise<QuantizationBenchmarkResponse> {
  return requestJson("/api/quantization/benchmark", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runParetoSweep(payload: {
  top_k: number;
  dimension: number;
}): Promise<ParetoSweepResponse> {
  return requestJson("/api/pareto/sweep", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
