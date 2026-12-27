"""Deterministic seeded G-agent sharding and tier-hash split assignment (zero leakage)."""

from __future__ import annotations

import hashlib
import random

from quiet_swarm.protocol import approx_token_count
from quiet_swarm.schemas import BenchmarkItem, ContextUnit, ShardView


def assign_deterministic_tier(
    benchmark: str,
    item_id: str,
    *,
    fit_frac: float = 0.40,
    dev_frac: float = 0.25,
    salt: str = "quiet-swarm-v1-sealed",
) -> str:
    """Hash-partition items deterministically into tier1_fit / tier2_dev / tier3_holdout."""
    digest = hashlib.sha256(f"{salt}:{benchmark}:{item_id}".encode("utf-8")).hexdigest()
    u = int(digest[:12], 16) / float(16**12)
    if u < fit_frac:
        return "tier1_fit"
    if u < (fit_frac + dev_frac):
        return "tier2_dev"
    return "tier3_holdout"


def _split_text_into_chunks(text: str, num_chunks: int) -> list[str]:
    """Deterministically partition a long text into `num_chunks` sentence/line-aware slices."""
    if num_chunks <= 1:
        return [text]
    lines = text.splitlines()
    if len(lines) >= num_chunks:
        chunks = []
        for i in range(num_chunks):
            start = (i * len(lines)) // num_chunks
            end = ((i + 1) * len(lines)) // num_chunks
            chunks.append("\n".join(lines[start:end]).strip())
        return chunks

    words = text.split()
    if len(words) >= num_chunks:
        chunks = []
        for i in range(num_chunks):
            start = (i * len(words)) // num_chunks
            end = ((i + 1) * len(words)) // num_chunks
            chunks.append(" ".join(words[start:end]).strip())
        return chunks

    chunks = [text] + ["" for _ in range(num_chunks - 1)]
    return chunks


def shard_benchmark_item(
    item: BenchmarkItem,
    g_agents: int,
    *,
    seed_salt: str = "quiet-swarm-shard-v1",
    distractor_pool: list[ContextUnit] | None = None,
) -> list[ShardView]:
    """Deterministically partition `item.units` across exactly `g_agents` disjoint shards.

    Properties guaranteed:
      1. Purely deterministic function of (item.benchmark, item.item_id, g_agents).
      2. When len(units) >= g_agents, distributes units evenly in shuffled order (no positional
         leakage such as evidence always landing in shard 0!).
      3. When len(units) < g_agents:
         - If a benchmark-native `distractor_pool` of non-evidence units from the SAME tier/benchmark
           is provided (e.g. scaling MuSiQue from 20 paragraphs to G=64 agents), pads empty slots with
           real benchmark distractor paragraphs (marked `is_evidence=False`).
         - Otherwise splits existing long units cleanly across the remaining shards so every agent
           receives a disjoint slice of the exact unmodified document (preserving exact total length L!).
      4. Tracks `oracle_has_evidence` strictly for post-hoc diagnostics (TSR/FSR/BSD)—never exposed
         in `ShardView.text`.
    """
    if g_agents < 2:
        raise ValueError(f"g_agents must be >= 2, got {g_agents}")

    seed_hex = hashlib.sha256(f"{seed_salt}:{item.benchmark}:{item.item_id}:{g_agents}".encode("utf-8")).hexdigest()
    rng = random.Random(int(seed_hex[:16], 16))

    units = list(item.units)
    if not units:
        raise ValueError(f"BenchmarkItem {item.benchmark}/{item.item_id} has zero context units.")

    # Case A: Fewer atomic units than G agents
    if len(units) < g_agents:
        if distractor_pool:
            needed = g_agents - len(units)
            existing_ids = {u.unit_id for u in units}
            eligible = [u for u in distractor_pool if u.unit_id not in existing_ids and not u.is_evidence]
            if len(eligible) >= needed:
                sampled = rng.sample(eligible, needed)
                units.extend(sampled)
            elif eligible:
                # Sample with deterministic wrap if pool is smaller than needed
                for idx in range(needed):
                    src = eligible[rng.randrange(len(eligible))]
                    units.append(
                        ContextUnit(
                            unit_id=f"{src.unit_id}__pad{idx}",
                            text=src.text,
                            is_evidence=False,
                            hop_index=None,
                            metadata={"padded_distractor": True},
                        )
                    )
        # If still fewer units than g_agents (e.g., single long document like BABILong), split units
        if len(units) < g_agents:
            expanded: list[ContextUnit] = []
            # Allocate chunks proportionally to text length, >= 1 per unit
            lengths = [max(1, len(u.text)) for u in units]
            total_len = sum(lengths)
            allocs = [1 for _ in units]
            remaining = g_agents - len(units)
            # Distribute extra chunks to longest units first
            order = sorted(range(len(units)), key=lambda i: lengths[i], reverse=True)
            for idx in range(remaining):
                allocs[order[idx % len(order)]] += 1

            for u, n_chunks in zip(units, allocs):
                if n_chunks == 1:
                    expanded.append(u)
                else:
                    sub_texts = _split_text_into_chunks(u.text, n_chunks)
                    ev_needles = [str(s).strip().lower() for s in u.metadata.get("evidence_sentences", []) if str(s).strip()]
                    for c_idx, sub_txt in enumerate(sub_texts):
                        if ev_needles:
                            sub_low = sub_txt.lower()
                            has_ev = any(needle in sub_low for needle in ev_needles)
                        else:
                            # If no sentence-level oracle annotations exist inside a single big doc,
                            # check exact ground-truth answer span presence conservatively
                            sub_low = sub_txt.lower()
                            has_ev = u.is_evidence and any(
                                a.strip().lower() in sub_low for a in item.answers if len(a.strip()) >= 3
                            )
                        expanded.append(
                            ContextUnit(
                                unit_id=f"{u.unit_id}__chunk{c_idx}",
                                text=sub_txt,
                                is_evidence=has_ev,
                                hop_index=u.hop_index if has_ev else None,
                                metadata=dict(u.metadata),
                            )
                        )
            units = expanded

    # Shuffle deterministically so evidence position has zero shard-index bias
    shuffled = list(units)
    rng.shuffle(shuffled)

    buckets: list[list[ContextUnit]] = [[] for _ in range(g_agents)]
    for idx, unit in enumerate(shuffled):
        buckets[idx % g_agents].append(unit)

    shards: list[ShardView] = []
    for k, bucket in enumerate(buckets):
        text = "\n\n---\n\n".join(u.text for u in bucket if u.text).strip()
        ev = any(u.is_evidence for u in bucket)
        hops = sorted({u.hop_index for u in bucket if u.hop_index is not None})
        shards.append(
            ShardView(
                shard_idx=k,
                total_agents=g_agents,
                unit_ids=[u.unit_id for u in bucket],
                text=text,
                oracle_has_evidence=ev,
                oracle_hop_indices=hops,
                approx_tokens=approx_token_count(text),
            )
        )
    return shards
