"""Integration tests against sealed unmodified community benchmark loaders (zero leakage, exact oracle labels)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quiet_swarm.benchmarks.babilong import load_babilong_file
from quiet_swarm.benchmarks.graphwalks import load_graphwalks
from quiet_swarm.benchmarks.longmemeval import load_longmemeval_s
from quiet_swarm.benchmarks.musique import load_musique_split
from quiet_swarm.benchmarks.sharding import shard_benchmark_item

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_CACHE = REPO_ROOT / "data" / "raw_cache"


def test_longmemeval_s_loader_and_int_answers() -> None:
    p = RAW_CACHE / "xiaowu0162__longmemeval-cleaned" / "longmemeval_s_cleaned.json"
    if not p.exists():
        pytest.skip("Raw LongMemEval-S cache not present")
    items = load_longmemeval_s(p, max_items=25)
    assert len(items) == 25
    assert all(isinstance(a, str) for it in items for a in it.answers)
    assert any(it.oracle_unit_ids for it in items)
    shards = shard_benchmark_item(items[0], g_agents=16)
    assert len(shards) == 16
    assert any(s.oracle_has_evidence for s in shards)


def test_musique_hop_oracle_and_disjoint_tiers() -> None:
    dev_p = RAW_CACHE / "bdsaglam__musique" / "musique_full_v1.0_dev.jsonl"
    if not dev_p.exists():
        pytest.skip("Raw MuSiQue cache not present")
    dev_items = load_musique_split(dev_p, source_split="dev", max_items=100)
    assert len(dev_items) == 100
    assert {it.tier for it in dev_items} == {"tier2_dev", "tier3_holdout"}
    # Confirm hop indices populated on supporting units
    ans_items = [it for it in dev_items if it.answerable]
    assert ans_items
    assert any(u.hop_index == 0 for u in ans_items[0].units if u.is_evidence)
    assert any((not it.answerable) for it in dev_items)


def test_graphwalks_causal_edge_oracle() -> None:
    gw_p = RAW_CACHE / "openai__graphwalks" / "graphwalks_128k_and_shorter.parquet"
    if not gw_p.exists():
        pytest.skip("Raw GraphWalks cache not present")
    items = load_graphwalks(gw_p, max_items=30)
    assert len(items) == 30
    assert any(it.category == "parents" for it in items)
    assert any(it.oracle_unit_ids for it in items)
    shards = shard_benchmark_item(items[0], g_agents=8)
    assert len(shards) == 8


def test_babilong_strictly_tier3_zeroshot() -> None:
    bp = RAW_CACHE / "RMT-team__babilong" / "data" / "qa2" / "16k.json"
    if not bp.exists():
        pytest.skip("Raw BABILong cache not present")
    items = load_babilong_file(bp, task_name="qa2", length_label="16k", max_items=10)
    assert len(items) == 10
    assert all(it.tier == "tier3_zeroshot" for it in items)
    assert all(it.metadata["n_detected_babi_facts"] >= 1 for it in items)


def test_sealed_manifests_zero_overlap() -> None:
    manifests_dir = REPO_ROOT / "data" / "manifests"
    summary_p = manifests_dir / "SEALED_SPLITS_SUMMARY.json"
    if not summary_p.exists():
        pytest.skip("Sealed manifests not yet built")
    for b_name in ("longmemeval_s", "musique", "graphwalks"):
        m = json.loads((manifests_dir / f"{b_name}_manifest.json").read_text(encoding="utf-8"))
        id_sets = {t: set(ids) for t, ids in m["item_ids"].items()}
        assert len(id_sets["tier1_fit"] & id_sets["tier2_dev"]) == 0
        assert len(id_sets["tier1_fit"] & id_sets["tier3_holdout"]) == 0
        assert len(id_sets["tier2_dev"] & id_sets["tier3_holdout"]) == 0
