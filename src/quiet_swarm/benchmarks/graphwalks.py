"""Official unmodified GraphWalks loader (`openai/graphwalks`) with exact causal subgraph oracle labels."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from pathlib import Path

import pyarrow.parquet as pq

from quiet_swarm.benchmarks.sharding import assign_deterministic_tier
from quiet_swarm.schemas import BenchmarkItem, ContextUnit

HF_REPO_ID = "openai/graphwalks"
DEFAULT_PARQUET = "graphwalks_128k_and_shorter.parquet"

_EDGE_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s*->\s*([A-Za-z0-9_]+)\s*$")
_PARENTS_NODE_RE = re.compile(r"parents\s+of\s+(?:node\s+)?([A-Za-z0-9_]+)", re.IGNORECASE)
_BFS_RE = re.compile(
    r"from\s+(?:node\s+)?([A-Za-z0-9_]+).*?depth\s+(\d+)",
    re.IGNORECASE | re.DOTALL,
)


def parse_graphwalks_prompt(prompt: str) -> tuple[list[tuple[str, str]], str]:
    """Extract target directed edges and exact operation instruction after `<end example>`."""
    marker = "<end example>"
    body = prompt[prompt.find(marker) + len(marker) :] if marker in prompt else prompt

    op_marker = "Operation:"
    if op_marker in body:
        edge_section, op_section = body.split(op_marker, 1)
    else:
        edge_section, op_section = body, ""

    edges: list[tuple[str, str]] = []
    for line in edge_section.splitlines():
        m = _EDGE_RE.match(line)
        if m:
            edges.append((m.group(1), m.group(2)))

    # Keep the concise operation line(s) before boilerplate formatting tail
    op_lines = [ln.strip() for ln in op_section.strip().splitlines() if ln.strip()]
    op_text = op_lines[0] if op_lines else op_section.strip()[:300]
    return edges, op_text


def compute_causal_edges(
    edges: list[tuple[str, str]],
    problem_type: str,
    operation_text: str,
) -> dict[tuple[str, str], int]:
    """Deterministically identify exact causal graph edges and hop depth for post-hoc diagnostics."""
    causal: dict[tuple[str, str], int] = {}
    if problem_type == "parents":
        m = _PARENTS_NODE_RE.search(operation_text)
        if m:
            target = m.group(1)
            for u, v in edges:
                if v == target:
                    causal[(u, v)] = 0
        return causal

    if problem_type == "bfs":
        m = _BFS_RE.search(operation_text)
        if m:
            start_node = m.group(1)
            max_depth = int(m.group(2))
            adj: dict[str, list[str]] = defaultdict(list)
            for u, v in edges:
                adj[u].append(v)
            dist: dict[str, int] = {start_node: 0}
            q: deque[str] = deque([start_node])
            while q:
                cur = q.popleft()
                d = dist[cur]
                if d >= max_depth:
                    continue
                for nxt in adj.get(cur, ()):
                    if nxt not in dist:
                        dist[nxt] = d + 1
                        causal[(cur, nxt)] = d
                        q.append(nxt)
                    elif dist[nxt] == d + 1:
                        causal[(cur, nxt)] = d
        return causal

    return causal


def load_graphwalks(
    raw_parquet: Path,
    *,
    tier_filter: str | None = None,
    max_items: int | None = None,
    chunk_count: int = 64,
) -> list[BenchmarkItem]:
    """Load unmodified `openai/graphwalks` parquet with edge-chunk ContextUnits."""
    tbl = pq.read_table(raw_parquet)
    prompts = tbl["prompt"].to_pylist()
    answer_nodes_col = tbl["answer_nodes"].to_pylist()
    problem_types = tbl["problem_type"].to_pylist()
    prompt_chars_col = tbl["prompt_chars"].to_pylist()

    items: list[BenchmarkItem] = []
    for idx, (prompt, ans_nodes, ptype, pchars) in enumerate(
        zip(prompts, answer_nodes_col, problem_types, prompt_chars_col)
    ):
        item_id = f"gw_{ptype}_{idx:04d}"
        tier = assign_deterministic_tier("graphwalks", item_id, fit_frac=0.40, dev_frac=0.25)
        if tier_filter is not None and tier != tier_filter:
            continue

        edges, op_text = parse_graphwalks_prompt(str(prompt))
        if not edges:
            continue
        causal_edge_hops = compute_causal_edges(edges, str(ptype), op_text)

        # Partition edges into up to `chunk_count` disjoint edge blocks for clean G-sharding
        n_blocks = min(max(1, len(edges)), chunk_count)
        units: list[ContextUnit] = []
        oracle_ids: list[str] = []
        for b in range(n_blocks):
            start = (b * len(edges)) // n_blocks
            end = ((b + 1) * len(edges)) // n_blocks
            block_edges = edges[start:end]
            block_hops = [causal_edge_hops[e] for e in block_edges if e in causal_edge_hops]
            has_ev = bool(block_hops)
            uid = f"{item_id}__e{b}"
            if has_ev:
                oracle_ids.append(uid)
            edge_txt = "Directed edges in your shard:\n" + "\n".join(f"{u} -> {v}" for u, v in block_edges)
            units.append(
                ContextUnit(
                    unit_id=uid,
                    text=edge_txt,
                    is_evidence=has_ev,
                    hop_index=min(block_hops) if block_hops else None,
                    metadata={"num_edges": len(block_edges)},
                )
            )

        clean_answers = [str(x).strip() for x in (ans_nodes or []) if str(x).strip()]
        question = (
            f"Directed Graph Operation ({ptype}): {op_text}\n"
            "Return the resulting set of node IDs as a comma-separated list (or `[]` if empty)."
        )
        items.append(
            BenchmarkItem(
                benchmark="graphwalks",
                item_id=item_id,
                tier=tier,
                question=question,
                answers=clean_answers,
                answerable=True,
                category=str(ptype),
                units=units,
                oracle_unit_ids=oracle_ids,
                metadata={"num_edges": len(edges), "prompt_chars": int(pchars)},
            )
        )
        if max_items is not None and len(items) >= max_items:
            break

    return items
