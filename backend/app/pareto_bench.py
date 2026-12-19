"""Real ef_search x M Recall/Latency Pareto Sweep over a 240-vector Multi-Layer HNSW Benchmark."""

from __future__ import annotations

import heapq
import math
import random
from functools import lru_cache
from typing import Dict, List, Set, Tuple

from app.schemas import ParetoPointOut, ParetoSweepRequest, ParetoSweepResponse

M_VALUES = [4, 8, 16]
EF_VALUES = [4, 8, 16, 32, 64, 128]
PARETO_CORPUS_SIZE = 240
PARETO_DIM = 8
PARETO_QUERY_COUNT = 24


def _euclid_nd(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


class BenchmarkHNSW:
    """Compact pure-Python multi-layer HNSW index over 240 8D vectors for Pareto sweeps."""

    def __init__(self, vectors: Tuple[Tuple[float, ...], ...], m: int):
        self.vectors = vectors
        self.m = m
        self.m_max0 = m * 2
        self.ef_construction = max(24, m * 3)
        self.max_layer = 0
        self.entry_point = 0
        self.neighbors: Dict[int, Dict[int, List[int]]] = {0: {}, 1: {}, 2: {}}
        self._build()

    def _search_layer(
        self, q: Tuple[float, ...], ep: int, ef: int, layer: int, dist_cache: Dict[int, float]
    ) -> Tuple[List[Tuple[float, int]], int]:
        def d_q(idx: int) -> float:
            if idx not in dist_cache:
                dist_cache[idx] = _euclid_nd(q, self.vectors[idx])
            return dist_cache[idx]

        visited: Set[int] = {ep}
        d0 = d_q(ep)
        cands: List[Tuple[float, int]] = [(d0, ep)]
        res: List[Tuple[float, int]] = [(-d0, ep)]
        hops = 0

        while cands:
            c_dist, c_idx = heapq.heappop(cands)
            if c_dist > -res[0][0] and len(res) >= ef:
                break
            hops += 1
            for nb in self.neighbors[layer].get(c_idx, []):
                if nb in visited:
                    continue
                visited.add(nb)
                nd = d_q(nb)
                if nd < -res[0][0] or len(res) < ef:
                    heapq.heappush(cands, (nd, nb))
                    heapq.heappush(res, (-nd, nb))
                    if len(res) > ef:
                        heapq.heappop(res)

        ranked = sorted([(-neg_d, idx) for neg_d, idx in res], key=lambda item: item[0])
        return ranked, hops

    def _build(self) -> None:
        rng = random.Random(31337 + self.m * 97)
        m_l = 1.0 / math.log(max(2, self.m))

        for idx, vec in enumerate(self.vectors):
            u = max(1e-6, rng.random())
            lvl = min(2, int(-math.log(u) * m_l))
            for lc in range(lvl + 1):
                self.neighbors[lc][idx] = []

            if idx == 0:
                self.entry_point = 0
                self.max_layer = lvl
                continue

            ep = self.entry_point
            ep_dist = _euclid_nd(vec, self.vectors[ep])

            for lc in range(self.max_layer, lvl, -1):
                changed = True
                while changed:
                    changed = False
                    for nb in self.neighbors[lc].get(ep, []):
                        nd = _euclid_nd(vec, self.vectors[nb])
                        if nd < ep_dist:
                            ep_dist = nd
                            ep = nb
                            changed = True

            for lc in range(min(lvl, self.max_layer), -1, -1):
                w, _ = self._search_layer(vec, ep, self.ef_construction, lc, {})
                max_conn = self.m_max0 if lc == 0 else self.m
                chosen = [nb for _, nb in w if nb != idx][:max_conn]
                self.neighbors[lc][idx] = list(chosen)
                for nb in chosen:
                    nb_list = self.neighbors[lc].setdefault(nb, [])
                    if idx not in nb_list:
                        nb_list.append(idx)
                    if len(nb_list) > max_conn:
                        nb_list.sort(key=lambda o: _euclid_nd(self.vectors[nb], self.vectors[o]))
                        self.neighbors[lc][nb] = nb_list[:max_conn]
                if w:
                    ep = w[0][1]

            if lvl > self.max_layer:
                self.max_layer = lvl
                self.entry_point = idx

    def query(self, q: Tuple[float, ...], ef_search: int, top_k: int) -> Tuple[List[int], int, int]:
        dist_cache: Dict[int, float] = {}

        def d_q(idx: int) -> float:
            if idx not in dist_cache:
                dist_cache[idx] = _euclid_nd(q, self.vectors[idx])
            return dist_cache[idx]

        ep = self.entry_point
        ep_dist = d_q(ep)
        hops = 1

        for lc in range(self.max_layer, 0, -1):
            changed = True
            while changed:
                changed = False
                for nb in self.neighbors[lc].get(ep, []):
                    nd = d_q(nb)
                    if nd < ep_dist:
                        ep_dist = nd
                        ep = nb
                        hops += 1
                        changed = True

        # Strictly run Layer-0 beam search with capacity = ef_search so ef_search=4 genuinely trades recall for speed
        ranked, l0_hops = self._search_layer(q, ep, ef_search, 0, dist_cache)
        return [idx for _, idx in ranked[:top_k]], len(dist_cache), hops + l0_hops


@lru_cache(maxsize=1)
def _build_pareto_benchmark_suite() -> Dict[str, object]:
    rng = random.Random(424242)
    centroids = [
        [rng.uniform(-2.0, 2.0) for _ in range(PARETO_DIM)] for _ in range(12)
    ]
    vectors: List[Tuple[float, ...]] = []
    for i in range(PARETO_CORPUS_SIZE):
        c = centroids[i % len(centroids)]
        vectors.append(tuple(c[d] + rng.gauss(0.0, 0.85) for d in range(PARETO_DIM)))
    vec_tuple = tuple(vectors)

    queries: List[Tuple[float, ...]] = []
    for q in range(PARETO_QUERY_COUNT):
        c = centroids[q % len(centroids)]
        queries.append(tuple(c[d] + rng.gauss(0.0, 1.05) for d in range(PARETO_DIM)))

    # Precompute exact brute-force neighbor rankings for all queries
    gt_orders: List[List[int]] = []
    for q in queries:
        order = sorted(range(PARETO_CORPUS_SIZE), key=lambda i: _euclid_nd(q, vec_tuple[i]))
        gt_orders.append(order)

    indices = {m: BenchmarkHNSW(vec_tuple, m=m) for m in M_VALUES}
    return {
        "vectors": vec_tuple,
        "queries": queries,
        "gt_orders": gt_orders,
        "indices": indices,
    }


@lru_cache(maxsize=16)
def run_pareto_sweep_cached(top_k: int, dimension: int) -> ParetoSweepResponse:
    suite = _build_pareto_benchmark_suite()
    queries: List[Tuple[float, ...]] = suite["queries"]  # type: ignore[assignment]
    gt_orders: List[List[int]] = suite["gt_orders"]  # type: ignore[assignment]
    indices: Dict[int, BenchmarkHNSW] = suite["indices"]  # type: ignore[assignment]

    dim_factor = dimension / 1536.0
    raw_points: List[ParetoPointOut] = []

    for m in M_VALUES:
        idx = indices[m]
        # Graph link memory overhead per 1M vectors: ~(M * 2 * 4 + 16) bytes/vector
        graph_ram_mb_1m = round(((m * 2 * 4 + 16) * 1_000_000) / (1024.0 * 1024.0), 1)

        for ef in EF_VALUES:
            recalls: List[float] = []
            ops_list: List[int] = []
            hops_list: List[int] = []
            for q_i, q in enumerate(queries):
                got_ids, dist_ops, hops = idx.query(q, ef_search=ef, top_k=top_k)
                gt_set = set(gt_orders[q_i][:top_k])
                recalls.append(len(set(got_ids) & gt_set) / max(1, top_k))
                ops_list.append(dist_ops)
                hops_list.append(hops)

            avg_recall = round(sum(recalls) / len(recalls), 4)
            avg_ops = round(sum(ops_list) / len(ops_list), 1)
            avg_hops = round(sum(hops_list) / len(hops_list), 1)
            ops_saved = round(max(0.0, (1.0 - avg_ops / PARETO_CORPUS_SIZE) * 100.0), 1)

            # Latency model grounded in real measured distance ops + random graph memory fetches
            p95_ms = round(
                0.55 + (avg_ops * 0.052 * (0.55 + 0.45 * dim_factor)) + avg_hops * 0.065,
                2,
            )
            p50_ms = max(0.35, p95_ms * 0.62)
            qps_core = int(round(1000.0 / p50_ms))

            raw_points.append(
                ParetoPointOut(
                    id=f"m{m}-ef{ef}",
                    m=m,
                    ef_search=ef,
                    recall_at_k=avg_recall,
                    avg_dist_ops=avg_ops,
                    brute_force_ops=PARETO_CORPUS_SIZE,
                    ops_saved_pct=ops_saved,
                    avg_hops=avg_hops,
                    p95_latency_ms=p95_ms,
                    qps_per_core=qps_core,
                    graph_ram_mb_per_1m=graph_ram_mb_1m,
                    is_pareto_optimal=False,
                )
            )

    # Identify true non-dominated Pareto frontier (maximize recall_at_k, minimize p95_latency_ms)
    pareto_ids: List[str] = []
    updated_points: List[ParetoPointOut] = []
    for p in raw_points:
        dominated = any(
            (other.id != p.id)
            and (other.recall_at_k >= p.recall_at_k)
            and (other.p95_latency_ms <= p.p95_latency_ms)
            and (other.recall_at_k > p.recall_at_k or other.p95_latency_ms < p.p95_latency_ms)
            for other in raw_points
        )
        is_opt = not dominated
        if is_opt:
            pareto_ids.append(p.id)
        updated_points.append(p.model_copy(update={"is_pareto_optimal": is_opt}))

    # Sort pareto frontier IDs by ascending latency for smooth SVG polyline rendering
    pareto_objs = sorted(
        [p for p in updated_points if p.is_pareto_optimal],
        key=lambda p: (p.p95_latency_ms, p.recall_at_k),
    )
    pareto_ids_sorted = [p.id for p in pareto_objs]

    # Pick recommended SLA operating point: lowest P95 latency achieving >= 0.95 recall (or best recall)
    sla_candidates = [p for p in updated_points if p.recall_at_k >= 0.95]
    if sla_candidates:
        recommended = min(sla_candidates, key=lambda p: (p.p95_latency_ms, -p.recall_at_k))
    else:
        recommended = max(updated_points, key=lambda p: (p.recall_at_k, -p.p95_latency_ms))

    max_recall = max(p.recall_at_k for p in updated_points)
    min_latency = min(p.p95_latency_ms for p in updated_points)

    return ParetoSweepResponse(
        top_k=top_k,
        dimension=dimension,
        query_count=PARETO_QUERY_COUNT,
        m_values=M_VALUES,
        ef_values=EF_VALUES,
        points=updated_points,
        pareto_frontier_ids=pareto_ids_sorted,
        recommended_sla_point=recommended,
        summary={
            "pareto_count": len(pareto_ids_sorted),
            "total_configs": len(updated_points),
            "max_recall_pct": round(max_recall * 100.0, 1),
            "min_p95_latency_ms": min_latency,
            "sla_target_pct": 95.0,
        },
    )


def run_pareto_sweep(req: ParetoSweepRequest) -> ParetoSweepResponse:
    return run_pareto_sweep_cached(req.top_k, req.dimension)
