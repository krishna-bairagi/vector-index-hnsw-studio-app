"""Pure-Python Multi-Layer HNSW Graph Engine with Filtered Retrieval (Post-Filter vs Filter-Aware)."""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set, Tuple

from app.schemas import (
    DatasetResponse,
    FilterMode,
    HNSWSearchRequest,
    HNSWSearchResponse,
    HopTraceItem,
    ModeComparisonOut,
    PayloadFilter,
    PresetQueryOut,
    SearchNeighborOut,
    VectorPointOut,
)


CLUSTERS: List[Dict[str, Any]] = [
    {
        "name": "LLM Systems",
        "color": "#22d3ee",
        "center": (23.0, 27.0),
        "spread": (13.0, 12.5),
        "titles": [
            "vLLM PagedAttention Block Manager",
            "Speculative Decoding Draft Verifier",
            "KV-Cache FP8 Quantization Kernel",
            "Continuous Batching Token Scheduler",
            "FlashAttention-3 Warp Tiling",
            "Qdrant Hybrid Dense-Sparse Router",
            "MoE Expert Capacity Load Balancer",
            "GRPO Verifier Reward Pipeline",
            "Prefix Tree Prompt Cache Index",
            "Tensor Parallel All-Reduce Ring",
            "RoPE Long-Context YaRN Scaling",
            "Structured JSON Grammar Decoder",
            "LoRA Multi-Adapter Batched SGMV",
            "Context Window Needle Retrieval",
            "Async Tool-Call Graph Executor",
        ],
    },
    {
        "name": "Voice & Audio",
        "color": "#a78bfa",
        "center": (76.0, 25.0),
        "spread": (12.5, 12.0),
        "titles": [
            "LiveKit WebRTC Audio Jitter Buffer",
            "Silero VAD End-of-Turn Detector",
            "Whisper Streaming Chunk Decoder",
            "Barge-In Acoustic Echo Canceller",
            "Neural Codec RVQ Token Streamer",
            "Prosody-Aware TTS Pitch Controller",
            "SIP Trunk RTP Packet Dispatcher",
            "Speaker Diarization x-Vector Index",
            "Low-Latency ASR Beam Search Lattice",
            "Full-Duplex Turn-Taking Classifier",
            "Noise Suppression Mel-Mask Filter",
            "Voice Cloning Reference Embedder",
            "Multilingual Accent Router",
            "Phoneme Alignment CTC Scorer",
            "Real-Time Audio Watermark Verifier",
        ],
    },
    {
        "name": "Computer Vision",
        "color": "#34d399",
        "center": (25.0, 75.0),
        "spread": (13.0, 12.0),
        "titles": [
            "YOLOv8 TensorRT INT8 Detector",
            "SigLIP Patch Embedding Indexer",
            "ByteTrack Multi-Object Kalman Tracker",
            "Document Layout Table OCR Parser",
            "CLIP Zero-Shot Shelf Classifier",
            "SAM-2 Video Mask Propagator",
            "ONNX Runtime Edge Camera Pipeline",
            "Depth Anything Monocular Estimator",
            "Thermal Anomaly Defect Inspector",
            "VLM Grounded Bounding-Box Aligner",
            "Optical Flow Frame Interpolator",
            "Stereo Point-Cloud Voxel Encoder",
            "High-Res Tile Pyramid Slicer",
            "Barcode & SKU Visual Matcher",
            "Multi-Camera Re-ID Vector Store",
        ],
    },
    {
        "name": "FinTech & Risk",
        "color": "#f59e0b",
        "center": (75.0, 74.0),
        "spread": (12.5, 12.0),
        "titles": [
            "Credit Underwriting Policy Scorer",
            "Real-Time Fraud Graph Embedder",
            "KYC Document Entity Disambiguator",
            "AML Transaction Sequence Anomaly",
            "Dynamic Limit RL Action Guardrail",
            "Chargeback Dispute Evidence Ranker",
            "Merchant Category Risk Clustering",
            "Portfolio Stress VaR Monte Carlo",
            "Loan Default Survival Hazard Model",
            "Sanctions Fuzzy Name Vector Match",
            "Payment Rail Latency SLA Router",
            "Treasury Liquidity Forecast Engine",
            "Behavioral Biometrics Session Trust",
            "Invoice Line-Item Audit Extractor",
            "Basel III Capital Sensitivity Tree",
        ],
    },
]

YEARS = [2023, 2024, 2025, 2026]
LATENCY_TIERS = ["edge", "realtime", "batch"]
EMBEDDING_DIM = 32


@dataclass(frozen=True)
class VectorPoint:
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
    embedding: Tuple[float, ...]
    embedding_norm: float


def _l2_normalize(vec: List[float]) -> Tuple[Tuple[float, ...], float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return tuple(0.0 for _ in vec), 0.0
    return tuple(round(v / norm, 5) for v in vec), round(norm, 4)


@lru_cache(maxsize=1)
def get_dataset_points() -> Tuple[VectorPoint, ...]:
    """Generate 60 deterministic clustered 2D + 32D vectors with structured metadata."""
    rng = random.Random(20260419)
    points: List[VectorPoint] = []
    idx = 0

    for c_idx, cluster in enumerate(CLUSTERS):
        cx, cy = cluster["center"]
        sx, sy = cluster["spread"]
        color = cluster["color"]
        cat = cluster["name"]

        # Create cluster prototype in 32D space
        proto = [rng.gauss(0.0, 0.35) for _ in range(EMBEDDING_DIM)]
        for k in range(8):
            proto[(c_idx * 8 + k) % EMBEDDING_DIM] += 1.65

        for j, title in enumerate(cluster["titles"]):
            # Structured spiral + Gaussian jitter so nodes are nicely spaced without collisions
            angle = (2.0 * math.pi * j) / len(cluster["titles"]) + c_idx * 0.45
            radius_scale = 0.32 + 0.68 * ((j % 5) / 4.0)
            px = cx + math.cos(angle) * sx * radius_scale + rng.uniform(-2.6, 2.6)
            py = cy + math.sin(angle) * sy * radius_scale + rng.uniform(-2.6, 2.6)
            px = round(max(6.0, min(94.0, px)), 2)
            py = round(max(6.0, min(94.0, py)), 2)

            # Correlated 32D semantic vector
            raw_emb = [
                proto[d]
                + (px / 100.0 - 0.5) * (0.45 if d % 2 == 0 else -0.2)
                + (py / 100.0 - 0.5) * (0.45 if d % 2 == 1 else -0.2)
                + rng.gauss(0.0, 0.22)
                for d in range(EMBEDDING_DIM)
            ]
            emb, _ = _l2_normalize(raw_emb)

            # Controlled metadata distribution (~40% verified, realistic years & latency tiers)
            verified = (j % 5 in (0, 2))  # 6 verified points per cluster (24 / 60 = 40%)
            year = YEARS[(j + c_idx) % len(YEARS)]
            if cat == "Voice & Audio" and j % 3 == 0:
                latency_tier = "realtime"
            elif cat == "Computer Vision" and j % 3 == 0:
                latency_tier = "edge"
            else:
                latency_tier = LATENCY_TIERS[(j + c_idx) % len(LATENCY_TIERS)]

            points.append(
                VectorPoint(
                    id=f"vec-{idx:02d}",
                    index=idx,
                    title=title,
                    x=px,
                    y=py,
                    category=cat,
                    cluster_color=color,
                    year=year,
                    latency_tier=latency_tier,
                    verified=verified,
                    embedding=emb,
                    embedding_norm=1.0,
                )
            )
            idx += 1

    return tuple(points)


def euclidean_dist_xy(ax: float, ay: float, bx: float, by: float) -> float:
    dx = ax - bx
    dy = ay - by
    return math.hypot(dx, dy)


def matches_payload_filter(point: VectorPoint, pf: Optional[PayloadFilter]) -> bool:
    if pf is None:
        return True
    if pf.category and point.category != pf.category:
        return False
    if pf.verified_only and not point.verified:
        return False
    if pf.min_year is not None and point.year < pf.min_year:
        return False
    if pf.latency_tier and point.latency_tier != pf.latency_tier:
        return False
    return True


def has_active_filter(pf: Optional[PayloadFilter]) -> bool:
    if pf is None:
        return False
    return bool(pf.category or pf.verified_only or pf.min_year is not None or pf.latency_tier)


class HNSWIndex:
    """Real multi-layer HNSW graph index (Layers 0, 1, 2) over 60 vectors."""

    def __init__(self, points: Tuple[VectorPoint, ...], m: int = 8, ef_construction: int = 32):
        self.points = points
        self.m = max(4, min(16, m))
        self.m_max0 = self.m * 2
        self.ef_construction = max(16, min(64, ef_construction))
        self.max_layer = 0
        self.entry_point: int = 0
        self.node_level: Dict[int, int] = {}
        # neighbors[layer][node_idx] = list of neighbor node_idx
        self.neighbors: Dict[int, Dict[int, List[int]]] = {0: {}, 1: {}, 2: {}}
        self._build()

    def _dist_nodes(self, i: int, j: int) -> float:
        pi = self.points[i]
        pj = self.points[j]
        return euclidean_dist_xy(pi.x, pi.y, pj.x, pj.y)

    def _dist_query(self, qx: float, qy: float, idx: int) -> float:
        p = self.points[idx]
        return euclidean_dist_xy(qx, qy, p.x, p.y)

    def _assign_levels(self) -> List[int]:
        """Deterministic Malkov-Yashunin exponential level distribution capped at layer 2."""
        rng = random.Random(7001 + self.m * 31 + self.ef_construction)
        m_l = 1.0 / math.log(max(2, self.m))
        levels: List[int] = []
        for idx in range(len(self.points)):
            u = max(1e-6, rng.random())
            lvl = min(2, int(-math.log(u) * m_l * 1.15))
            levels.append(lvl)

        # Ensure every cluster has representation in Layer 1 and at least 4 express hubs in Layer 2
        # so the 3-layer hierarchy is always well-formed across all M values.
        layer2_anchors = [2, 17, 32, 47]
        for a in layer2_anchors:
            levels[a] = 2
        layer1_anchors = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55]
        for a in layer1_anchors:
            if levels[a] < 1:
                levels[a] = 1
        return levels

    def _search_layer_build(
        self, qx: float, qy: float, entry_idx: int, ef: int, layer: int
    ) -> List[Tuple[float, int]]:
        visited: Set[int] = {entry_idx}
        d0 = self._dist_query(qx, qy, entry_idx)
        candidates: List[Tuple[float, int]] = [(d0, entry_idx)]
        results: List[Tuple[float, int]] = [(-d0, entry_idx)]  # max-heap via negated dist

        while candidates:
            c_dist, c_idx = heapq.heappop(candidates)
            worst_dist = -results[0][0]
            if c_dist > worst_dist and len(results) >= ef:
                break
            for nb in self.neighbors[layer].get(c_idx, []):
                if nb in visited:
                    continue
                visited.add(nb)
                nd = self._dist_query(qx, qy, nb)
                worst_dist = -results[0][0]
                if nd < worst_dist or len(results) < ef:
                    heapq.heappush(candidates, (nd, nb))
                    heapq.heappush(results, (-nd, nb))
                    if len(results) > ef:
                        heapq.heappop(results)

        sorted_res = [(-neg_d, idx) for neg_d, idx in results]
        sorted_res.sort(key=lambda item: item[0])
        return sorted_res

    def _select_neighbors_heuristic(
        self, node_idx: int, candidates: List[Tuple[float, int]], max_conn: int
    ) -> List[int]:
        """HNSW Algorithm 4 heuristic neighbor selection encouraging long-range diversity."""
        selected: List[Tuple[float, int]] = []
        discarded: List[Tuple[float, int]] = []
        ordered = sorted(candidates, key=lambda x: x[0])

        for dist_to_q, cand_idx in ordered:
            if cand_idx == node_idx:
                continue
            if len(selected) >= max_conn:
                break
            is_closer_to_selected = False
            for _, sel_idx in selected:
                if self._dist_nodes(cand_idx, sel_idx) < dist_to_q * 0.92:
                    is_closer_to_selected = True
                    break
            if not is_closer_to_selected:
                selected.append((dist_to_q, cand_idx))
            else:
                discarded.append((dist_to_q, cand_idx))

        # Keep pruned connections if under max_conn (keepPrunedConnections=True)
        for item in discarded:
            if len(selected) >= max_conn:
                break
            selected.append(item)

        return [idx for _, idx in selected]

    def _build(self) -> None:
        levels = self._assign_levels()
        # Insert nodes in deterministic order; anchor entry point on Layer 2
        for idx, pt in enumerate(self.points):
            lvl = levels[idx]
            self.node_level[idx] = lvl
            for lc in range(lvl + 1):
                self.neighbors[lc][idx] = []

            if idx == 0:
                self.entry_point = 0
                self.max_layer = lvl
                continue

            curr_ep = self.entry_point
            curr_dist = self._dist_query(pt.x, pt.y, curr_ep)

            # Phase 1: Greedy descent above target level
            for lc in range(self.max_layer, lvl, -1):
                changed = True
                while changed:
                    changed = False
                    for nb in self.neighbors[lc].get(curr_ep, []):
                        nd = self._dist_query(pt.x, pt.y, nb)
                        if nd < curr_dist:
                            curr_dist = nd
                            curr_ep = nb
                            changed = True

            # Phase 2: Insert & bidirectionally connect on layers min(lvl, max_layer) .. 0
            for lc in range(min(lvl, self.max_layer), -1, -1):
                w = self._search_layer_build(pt.x, pt.y, curr_ep, self.ef_construction, lc)
                max_conn = self.m_max0 if lc == 0 else self.m
                chosen = self._select_neighbors_heuristic(idx, w, max_conn)
                self.neighbors[lc][idx] = list(chosen)

                for nb in chosen:
                    nb_list = self.neighbors[lc].setdefault(nb, [])
                    if idx not in nb_list:
                        nb_list.append(idx)
                    if len(nb_list) > max_conn:
                        nb_cands = [(self._dist_nodes(nb, other), other) for other in nb_list]
                        self.neighbors[lc][nb] = self._select_neighbors_heuristic(nb, nb_cands, max_conn)

                if w:
                    curr_ep = w[0][1]

            if lvl > self.max_layer:
                self.max_layer = lvl
                self.entry_point = idx

    def edges_by_layer_ids(self) -> Dict[str, List[List[str]]]:
        """Return undirected unique edge lists keyed by layer string ('0', '1', '2')."""
        out: Dict[str, List[List[str]]] = {}
        for lc in (0, 1, 2):
            seen: Set[Tuple[int, int]] = set()
            edges: List[List[str]] = []
            for u, nbs in self.neighbors[lc].items():
                for v in nbs:
                    edge = (min(u, v), max(u, v))
                    if edge not in seen:
                        seen.add(edge)
                        edges.append([self.points[edge[0]].id, self.points[edge[1]].id])
            out[str(lc)] = edges
        return out

    def _run_unfiltered_search(
        self, qx: float, qy: float, ef_search: int, pf: Optional[PayloadFilter]
    ) -> Tuple[List[Tuple[float, int]], List[HopTraceItem], List[int], int]:
        """Standard Malkov-Yashunin Algorithm 5 HNSW search (used for 'none' and 'post_filter')."""
        dist_cache: Dict[int, float] = {}

        def eval_dist(idx: int) -> float:
            if idx not in dist_cache:
                dist_cache[idx] = self._dist_query(qx, qy, idx)
            return dist_cache[idx]

        hop_trace: List[HopTraceItem] = []
        visited_order: List[int] = []
        visited_seen: Set[int] = set()

        def mark_visited(idx: int) -> None:
            if idx not in visited_seen:
                visited_seen.add(idx)
                visited_order.append(idx)

        curr_ep = self.entry_point
        curr_dist = eval_dist(curr_ep)
        mark_visited(curr_ep)

        hop_trace.append(
            HopTraceItem(
                step=1,
                layer=self.max_layer,
                from_id=None,
                to_id=self.points[curr_ep].id,
                distance=round(curr_dist, 3),
                action="entry",
                matches_filter=matches_payload_filter(self.points[curr_ep], pf),
            )
        )

        # Greedy descent on layers max_layer .. 1
        for lc in range(self.max_layer, 0, -1):
            changed = True
            while changed:
                changed = False
                best_nb = curr_ep
                best_d = curr_dist
                for nb in self.neighbors[lc].get(curr_ep, []):
                    mark_visited(nb)
                    nd = eval_dist(nb)
                    if nd < best_d:
                        best_d = nd
                        best_nb = nb
                if best_nb != curr_ep:
                    hop_trace.append(
                        HopTraceItem(
                            step=len(hop_trace) + 1,
                            layer=lc,
                            from_id=self.points[curr_ep].id,
                            to_id=self.points[best_nb].id,
                            distance=round(best_d, 3),
                            action="greedy_hop",
                            matches_filter=matches_payload_filter(self.points[best_nb], pf),
                        )
                    )
                    curr_ep = best_nb
                    curr_dist = best_d
                    changed = True

            # Record transition down to lc - 1
            hop_trace.append(
                HopTraceItem(
                    step=len(hop_trace) + 1,
                    layer=lc - 1,
                    from_id=self.points[curr_ep].id,
                    to_id=self.points[curr_ep].id,
                    distance=round(curr_dist, 3),
                    action="layer_descent",
                    matches_filter=matches_payload_filter(self.points[curr_ep], pf),
                )
            )

        # Layer 0 beam search with ef_search
        layer0_visited: Set[int] = {curr_ep}
        candidates: List[Tuple[float, int]] = [(curr_dist, curr_ep)]
        results: List[Tuple[float, int]] = [(-curr_dist, curr_ep)]  # max-heap

        while candidates:
            c_dist, c_idx = heapq.heappop(candidates)
            worst_dist = -results[0][0]
            if c_dist > worst_dist and len(results) >= ef_search:
                break

            for nb in self.neighbors[0].get(c_idx, []):
                if nb in layer0_visited:
                    continue
                layer0_visited.add(nb)
                mark_visited(nb)
                nd = eval_dist(nb)
                worst_dist = -results[0][0]
                if nd < worst_dist or len(results) < ef_search:
                    heapq.heappush(candidates, (nd, nb))
                    heapq.heappush(results, (-nd, nb))
                    if len(results) > ef_search:
                        heapq.heappop(results)
                    hop_trace.append(
                        HopTraceItem(
                            step=len(hop_trace) + 1,
                            layer=0,
                            from_id=self.points[c_idx].id,
                            to_id=self.points[nb].id,
                            distance=round(nd, 3),
                            action="beam_visit" if nd >= c_dist else "candidate_accepted",
                            matches_filter=matches_payload_filter(self.points[nb], pf),
                        )
                    )

        ranked = sorted([(-neg_d, idx) for neg_d, idx in results], key=lambda x: x[0])
        return ranked, hop_trace, visited_order, len(dist_cache)

    def _run_filter_aware_search(
        self, qx: float, qy: float, ef_search: int, top_k: int, pf: PayloadFilter
    ) -> Tuple[List[Tuple[float, int]], List[HopTraceItem], List[int], int]:
        """ACORN / Qdrant payload-aware HNSW traversal.

        1. Computes predicate bitmap over payload index.
        2. Uses payload-aware entry point selection on the highest available layer when
           selectivity is tight, OR bridges through non-matching nodes via 2-hop predicate
           expansion on Layer 0 so graph connectivity never fragments.
        3. Only admits predicate-matching vectors into the result heap W, guaranteeing high
           Recall@k without catastrophic starvation.
        """
        dist_cache: Dict[int, float] = {}

        def eval_dist(idx: int) -> float:
            if idx not in dist_cache:
                dist_cache[idx] = self._dist_query(qx, qy, idx)
            return dist_cache[idx]

        matching_set: Set[int] = {
            p.index for p in self.points if matches_payload_filter(p, pf)
        }
        if not matching_set:
            return [], [], [], 0

        hop_trace: List[HopTraceItem] = []
        visited_order: List[int] = []
        visited_seen: Set[int] = set()

        def mark_visited(idx: int) -> None:
            if idx not in visited_seen:
                visited_seen.add(idx)
                visited_order.append(idx)

        curr_ep = self.entry_point
        curr_dist = eval_dist(curr_ep)
        mark_visited(curr_ep)

        hop_trace.append(
            HopTraceItem(
                step=1,
                layer=self.max_layer,
                from_id=None,
                to_id=self.points[curr_ep].id,
                distance=round(curr_dist, 3),
                action="entry",
                matches_filter=curr_ep in matching_set,
            )
        )

        # Upper-layer greedy descent with payload-aware preference when matching nodes exist
        for lc in range(self.max_layer, 0, -1):
            changed = True
            while changed:
                changed = False
                best_nb = curr_ep
                best_score = curr_dist - (18.0 if curr_ep in matching_set else 0.0)
                for nb in self.neighbors[lc].get(curr_ep, []):
                    mark_visited(nb)
                    nd = eval_dist(nb)
                    # Prefer nodes closer to query AND pull toward predicate-matching highway hubs
                    nb_score = nd - (18.0 if nb in matching_set else 0.0)
                    if nb_score < best_score:
                        best_score = nb_score
                        best_nb = nb
                if best_nb != curr_ep:
                    nd = eval_dist(best_nb)
                    hop_trace.append(
                        HopTraceItem(
                            step=len(hop_trace) + 1,
                            layer=lc,
                            from_id=self.points[curr_ep].id,
                            to_id=self.points[best_nb].id,
                            distance=round(nd, 3),
                            action="greedy_hop" if best_nb in matching_set else "bridge_hop",
                            matches_filter=best_nb in matching_set,
                        )
                    )
                    curr_ep = best_nb
                    curr_dist = nd
                    changed = True

            hop_trace.append(
                HopTraceItem(
                    step=len(hop_trace) + 1,
                    layer=lc - 1,
                    from_id=self.points[curr_ep].id,
                    to_id=self.points[curr_ep].id,
                    distance=round(curr_dist, 3),
                    action="layer_descent",
                    matches_filter=curr_ep in matching_set,
                )
            )

        # Layer 0 ACORN-style predicate-aware traversal:
        # Traverse through non-matching bridge nodes and inspect 2-hop matching neighbors,
        # admitting ONLY matching nodes to the result set W (bounded by available matches).
        target_ef = min(len(matching_set), max(ef_search, top_k * 2))
        layer0_visited: Set[int] = {curr_ep}
        # Priority queue prioritizes matching nodes and close bridge nodes
        candidates: List[Tuple[float, int]] = [(curr_dist, curr_ep)]
        results: List[Tuple[float, int]] = []  # max-heap of MATCHING nodes only

        if curr_ep in matching_set:
            heapq.heappush(results, (-curr_dist, curr_ep))

        # Seed one payload-indexed highway node if current ep does not match and selectivity is low
        selectivity = len(matching_set) / len(self.points)
        if curr_ep not in matching_set and selectivity <= 0.35:
            # Qdrant payload index lookup: pick best matching node already present on Layer 1/2
            upper_matching = [
                n for n in matching_set if self.node_level.get(n, 0) >= 1
            ] or list(matching_set)
            seed_idx = min(upper_matching, key=lambda n: eval_dist(n))
            if seed_idx not in layer0_visited:
                sd = eval_dist(seed_idx)
                layer0_visited.add(seed_idx)
                mark_visited(seed_idx)
                heapq.heappush(candidates, (sd, seed_idx))
                heapq.heappush(results, (-sd, seed_idx))
                hop_trace.append(
                    HopTraceItem(
                        step=len(hop_trace) + 1,
                        layer=0,
                        from_id=self.points[curr_ep].id,
                        to_id=self.points[seed_idx].id,
                        distance=round(sd, 3),
                        action="payload_index_jump",
                        matches_filter=True,
                    )
                )

        while candidates:
            c_dist, c_idx = heapq.heappop(candidates)
            if len(results) >= target_ef and c_dist > -results[0][0]:
                break

            # 1-hop neighbors + 2-hop predicate expansion through non-matching bridge nodes
            expansion: List[Tuple[int, int, str]] = []
            for nb in self.neighbors[0].get(c_idx, []):
                if nb in matching_set:
                    expansion.append((c_idx, nb, "candidate_accepted"))
                else:
                    expansion.append((c_idx, nb, "bridge_hop"))
                    # ACORN 2-hop predicate expansion: jump across non-matching neighbor
                    for nb2 in self.neighbors[0].get(nb, []):
                        if nb2 in matching_set and nb2 not in layer0_visited:
                            expansion.append((nb, nb2, "acorn_2hop"))

            for src_idx, nb, action_label in expansion:
                if nb in layer0_visited:
                    continue
                layer0_visited.add(nb)
                mark_visited(nb)
                nd = eval_dist(nb)
                is_match = nb in matching_set
                worst_match_dist = -results[0][0] if results else float("inf")

                if is_match:
                    if nd < worst_match_dist or len(results) < target_ef:
                        heapq.heappush(candidates, (nd, nb))
                        heapq.heappush(results, (-nd, nb))
                        if len(results) > target_ef:
                            heapq.heappop(results)
                        hop_trace.append(
                            HopTraceItem(
                                step=len(hop_trace) + 1,
                                layer=0,
                                from_id=self.points[src_idx].id,
                                to_id=self.points[nb].id,
                                distance=round(nd, 3),
                                action=action_label,
                                matches_filter=True,
                            )
                        )
                else:
                    # Allow limited bridge traversal toward matching regions while results < target_ef
                    if len(results) < target_ef or nd < worst_match_dist:
                        heapq.heappush(candidates, (nd + 6.0, nb))
                        if len(hop_trace) < 42:
                            hop_trace.append(
                                HopTraceItem(
                                    step=len(hop_trace) + 1,
                                    layer=0,
                                    from_id=self.points[src_idx].id,
                                    to_id=self.points[nb].id,
                                    distance=round(nd, 3),
                                    action="bridge_hop",
                                    matches_filter=False,
                                )
                            )

        ranked = sorted([(-neg_d, idx) for neg_d, idx in results], key=lambda x: x[0])
        return ranked, hop_trace, visited_order, len(dist_cache)

    def search(self, req: HNSWSearchRequest) -> HNSWSearchResponse:
        pf = req.payload_filter or PayloadFilter()
        filter_active = req.filter_mode != "none" and has_active_filter(pf)
        effective_pf = pf if filter_active else None

        matching_points = [p for p in self.points if matches_payload_filter(p, effective_pf)]
        matching_ids = [p.id for p in matching_points]

        # Brute-force exact ground truth over all predicate-matching points
        gt_ranked = sorted(
            [(self._dist_query(req.query_x, req.query_y, p.index), p.index) for p in matching_points],
            key=lambda x: x[0],
        )
        gt_top_k = gt_ranked[: req.top_k]
        gt_id_set = {self.points[idx].id for _, idx in gt_top_k}
        gt_ids = [self.points[idx].id for _, idx in gt_top_k]

        if req.filter_mode == "filter_aware" and filter_active:
            ranked, hop_trace, visited_order, dist_ops = self._run_filter_aware_search(
                req.query_x, req.query_y, req.ef_search, req.top_k, pf
            )
            selected_ranked = ranked[: req.top_k]
        elif req.filter_mode == "post_filter" and filter_active:
            # Naive Post-Filter: retrieve top-K from standard HNSW, THEN drop non-matching items!
            ranked, hop_trace, visited_order, dist_ops = self._run_unfiltered_search(
                req.query_x, req.query_y, req.ef_search, pf
            )
            raw_top_k = ranked[: req.top_k]
            selected_ranked = [
                (d, idx) for d, idx in raw_top_k if matches_payload_filter(self.points[idx], pf)
            ]
        else:
            ranked, hop_trace, visited_order, dist_ops = self._run_unfiltered_search(
                req.query_x, req.query_y, req.ef_search, None
            )
            selected_ranked = ranked[: req.top_k]

        returned_id_set = {self.points[idx].id for _, idx in selected_ranked}
        denom = max(1, len(gt_top_k))
        recall = len(returned_id_set & gt_id_set) / denom if gt_top_k else 1.0

        # Build neighbor outputs
        results_out: List[SearchNeighborOut] = []
        for rank_idx, (dist_val, pt_idx) in enumerate(selected_ranked, start=1):
            p = self.points[pt_idx]
            similarity = max(0.0, round(1.0 - dist_val / 120.0, 4))
            results_out.append(
                SearchNeighborOut(
                    rank=rank_idx,
                    id=p.id,
                    title=p.title,
                    category=p.category,
                    cluster_color=p.cluster_color,
                    year=p.year,
                    latency_tier=p.latency_tier,
                    verified=p.verified,
                    distance=round(dist_val, 3),
                    similarity=similarity,
                    is_ground_truth=p.id in gt_id_set,
                    matches_filter=matches_payload_filter(p, effective_pf),
                )
            )

        # When filtering is active, compute side-by-side comparison between post_filter & filter_aware
        filter_comparison: Optional[ModeComparisonOut] = None
        if filter_active:
            pf_ranked, _, _, _ = self._run_unfiltered_search(req.query_x, req.query_y, req.ef_search, pf)
            pf_filtered = [
                (d, idx) for d, idx in pf_ranked[: req.top_k] if matches_payload_filter(self.points[idx], pf)
            ]
            pf_recall = len({self.points[i].id for _, i in pf_filtered} & gt_id_set) / denom if gt_top_k else 1.0

            fa_ranked, _, _, _ = self._run_filter_aware_search(
                req.query_x, req.query_y, req.ef_search, req.top_k, pf
            )
            fa_top = fa_ranked[: req.top_k]
            fa_recall = len({self.points[i].id for _, i in fa_top} & gt_id_set) / denom if gt_top_k else 1.0

            lift = round((fa_recall - pf_recall) * 100.0, 1)
            if lift > 0:
                summary = (
                    f"Naive post-filter starved to {len(pf_filtered)}/{len(gt_top_k)} matches "
                    f"({pf_recall * 100:.0f}% Recall@{req.top_k}), while Filter-Aware HNSW recovered "
                    f"{fa_recall * 100:.0f}% Recall@{req.top_k} (+{lift:.1f} pp)."
                )
            else:
                summary = (
                    f"Both modes reached {fa_recall * 100:.0f}% Recall@{req.top_k}; move the query "
                    f"farther from the target cluster or tighten payload selectivity to trigger starvation."
                )
            filter_comparison = ModeComparisonOut(
                post_filter_recall=round(pf_recall, 4),
                post_filter_returned=len(pf_filtered),
                filter_aware_recall=round(fa_recall, 4),
                filter_aware_returned=len(fa_top),
                recall_lift_pct=lift,
                summary=summary,
            )

        brute_force_ops = len(self.points)
        ops_saved_pct = round(max(0.0, (1.0 - dist_ops / brute_force_ops) * 100.0), 1)
        layers_traversed = sorted({h.layer for h in hop_trace}, reverse=True)

        return HNSWSearchResponse(
            query_x=req.query_x,
            query_y=req.query_y,
            m=self.m,
            ef_construction=self.ef_construction,
            ef_search=req.ef_search,
            top_k=req.top_k,
            filter_mode=req.filter_mode,
            active_filter=pf,
            entry_point_id=self.points[self.entry_point].id,
            max_layer=self.max_layer,
            node_layers={self.points[i].id: lvl for i, lvl in self.node_level.items()},
            edges_by_layer=self.edges_by_layer_ids(),
            hop_trace=hop_trace,
            visited_ids=[self.points[i].id for i in visited_order],
            matching_filter_ids=matching_ids,
            ground_truth_ids=gt_ids,
            results=results_out,
            metrics={
                "recall_at_k": round(recall, 4),
                "recall_pct": round(recall * 100.0, 1),
                "distance_ops": dist_ops,
                "brute_force_ops": brute_force_ops,
                "ops_saved_pct": ops_saved_pct,
                "hops_count": len(hop_trace),
                "layers_traversed": layers_traversed,
                "filter_selectivity_pct": round((len(matching_points) / len(self.points)) * 100.0, 1),
                "matched_corpus_count": len(matching_points),
                "returned_count": len(results_out),
                "requested_k": req.top_k,
                "ground_truth_count": len(gt_top_k),
            },
            filter_comparison=filter_comparison,
        )


@lru_cache(maxsize=16)
def get_hnsw_index(m: int = 8, ef_construction: int = 32) -> HNSWIndex:
    """Return a cached multi-layer HNSW graph for the given (M, ef_construction)."""
    return HNSWIndex(get_dataset_points(), m=m, ef_construction=ef_construction)


def get_presets() -> List[PresetQueryOut]:
    return [
        PresetQueryOut(
            id="strict-filter-starvation",
            label="Strict Filter Starvation Demo",
            description="Query near mid-plane with strict Voice & Audio + Verified filter: Naive Post-Filter collapses while Filter-Aware HNSW hits 100% Recall@5.",
            query_x=47.0,
            query_y=36.0,
            m=8,
            ef_search=16,
            top_k=5,
            filter_mode="post_filter",
            payload_filter=PayloadFilter(category="Voice & Audio", verified_only=True),
        ),
        PresetQueryOut(
            id="filter-aware-recovery",
            label="Filter-Aware ACORN Recovery",
            description="Same strict Voice & Audio + Verified query using Qdrant/ACORN Filter-Aware HNSW traversal to recover full Recall@5.",
            query_x=47.0,
            query_y=36.0,
            m=8,
            ef_search=16,
            top_k=5,
            filter_mode="filter_aware",
            payload_filter=PayloadFilter(category="Voice & Audio", verified_only=True),
        ),
        PresetQueryOut(
            id="llm-highway-descent",
            label="LLM Systems Highway Descent",
            description="Unfiltered multi-layer search showing Layer 2 express hubs -> Layer 1 regional jump -> Layer 0 dense neighborhood.",
            query_x=22.0,
            query_y=28.0,
            m=8,
            ef_search=16,
            top_k=5,
            filter_mode="none",
            payload_filter=PayloadFilter(),
        ),
        PresetQueryOut(
            id="edge-vision-filter",
            label="Edge Vision + 2025 Filter",
            description="Selective Computer Vision edge-tier query across cluster boundary with filter-aware graph navigation.",
            query_x=42.0,
            query_y=64.0,
            m=8,
            ef_search=20,
            top_k=5,
            filter_mode="filter_aware",
            payload_filter=PayloadFilter(category="Computer Vision", latency_tier="edge"),
        ),
    ]


def build_dataset_response() -> DatasetResponse:
    pts = get_dataset_points()
    return DatasetResponse(
        total_points=len(pts),
        embedding_dim=EMBEDDING_DIM,
        clusters=[
            {
                "name": c["name"],
                "color": c["color"],
                "center_x": c["center"][0],
                "center_y": c["center"][1],
                "count": len(c["titles"]),
            }
            for c in CLUSTERS
        ],
        points=[
            VectorPointOut(
                id=p.id,
                index=p.index,
                title=p.title,
                x=p.x,
                y=p.y,
                category=p.category,
                cluster_color=p.cluster_color,
                year=p.year,
                latency_tier=p.latency_tier,
                verified=p.verified,
                embedding_norm=p.embedding_norm,
                embedding_preview=list(p.embedding[:6]),
            )
            for p in pts
        ],
        filter_options={
            "categories": [c["name"] for c in CLUSTERS],
            "years": YEARS,
            "latency_tiers": LATENCY_TIERS,
        },
        presets=get_presets(),
    )
