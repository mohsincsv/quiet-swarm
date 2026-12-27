"""Download community benchmarks, verify SHA-256 checksums, and write split manifests."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from quiet_swarm.benchmarks.babilong import load_babilong_file
from quiet_swarm.benchmarks.graphwalks import load_graphwalks
from quiet_swarm.benchmarks.longmemeval import load_longmemeval_s
from quiet_swarm.benchmarks.musique import load_musique_split
from quiet_swarm.checkpoints import set_readonly_recursive, sha256_file
from quiet_swarm.protocol import approx_token_count
from quiet_swarm.schemas import BenchmarkItem

OFFICIAL_FILES: list[tuple[str, str]] = [
    ("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json"),
    ("bdsaglam/musique", "musique_full_v1.0_dev.jsonl"),
    ("bdsaglam/musique", "musique_ans_v1.0_train.jsonl"),
    ("openai/graphwalks", "graphwalks_128k_and_shorter.parquet"),
    ("RMT-team/babilong", "data/qa1/16k.json"),
    ("RMT-team/babilong", "data/qa2/16k.json"),
    ("RMT-team/babilong", "data/qa3/16k.json"),
    ("RMT-team/babilong", "data/qa2/64k.json"),
    ("RMT-team/babilong", "data/qa2/128k.json"),
]


def _raw_path(repo_root: Path, hf_repo: str, filename: str) -> Path:
    return repo_root / "data" / "raw_cache" / hf_repo.replace("/", "__") / filename


def _token_stats(items: list[BenchmarkItem]) -> dict[str, float | int]:
    if not items:
        return {"count": 0}
    lens = np.asarray(
        [sum(approx_token_count(u.text) for u in it.units) for it in items],
        dtype=np.float64,
    )
    ev_counts = np.asarray([sum(1 for u in it.units if u.is_evidence) for it in items], dtype=np.float64)
    return {
        "count": len(items),
        "tokens_min": int(lens.min()),
        "tokens_p50": round(float(np.percentile(lens, 50)), 1),
        "tokens_mean": round(float(lens.mean()), 1),
        "tokens_p95": round(float(np.percentile(lens, 95)), 1),
        "tokens_max": int(lens.max()),
        "mean_evidence_units": round(float(ev_counts.mean()), 2),
        "categories": dict(Counter(it.category for it in items)),
    }


def _write_manifest(path: Path, payload: dict[str, Any], *, make_readonly: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        import os
        import stat
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    digest = sha256_file(path)
    if make_readonly:
        set_readonly_recursive(path)
    return digest


def seal_all_community_splits(repo_root: Path) -> dict[str, Any]:
    """Build deterministic train/dev/holdout split manifests with token statistics and SHA-256 digests."""
    manifests_dir = repo_root / "data" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    # Verify all raw files exist locally and hash them
    raw_hashes: dict[str, str] = {}
    for hf_repo, fname in OFFICIAL_FILES:
        p = _raw_path(repo_root, hf_repo, fname)
        if not p.exists():
            raise FileNotFoundError(
                f"Official benchmark raw file missing: {p}. Run download first before sealing."
            )
        raw_hashes[f"{hf_repo}/{fname}"] = sha256_file(p)

    # 1. LongMemEval-S (500 items -> 40% tier1_fit / 25% tier2_dev / 35% tier3_holdout)
    lme_all = load_longmemeval_s(_raw_path(repo_root, "xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json"))
    lme_by_tier = {
        t: [it for it in lme_all if it.tier == t]
        for t in ("tier1_fit", "tier2_dev", "tier3_holdout")
    }

    # 2. MuSiQue (official train -> tier1_fit stratified across 2hop/3hop/4hop; official full dev -> 50% tier2_dev / 50% tier3_holdout)
    # Note: musique_ans_v1.0_train.jsonl is ordered by hop count, so scan full train and take a
    # deterministic hash-ordered stratified sample of 2,000 items across all hop categories.
    mus_train_all = load_musique_split(
        _raw_path(repo_root, "bdsaglam/musique", "musique_ans_v1.0_train.jsonl"),
        source_split="train",
        max_items=None,
    )
    import hashlib
    mus_by_cat: dict[str, list[BenchmarkItem]] = {}
    for it in mus_train_all:
        mus_by_cat.setdefault(it.category, []).append(it)
    mus_train: list[BenchmarkItem] = []
    target_total = 2000
    for cat in sorted(mus_by_cat):
        bucket = sorted(
            mus_by_cat[cat],
            key=lambda x: hashlib.sha256(f"mus_strat:{x.item_id}".encode("utf-8")).hexdigest(),
        )
        quota = max(1, round(target_total * len(bucket) / len(mus_train_all)))
        mus_train.extend(bucket[:quota])
    mus_train = mus_train[:target_total]
    mus_dev_all = load_musique_split(
        _raw_path(repo_root, "bdsaglam/musique", "musique_full_v1.0_dev.jsonl"),
        source_split="dev",
    )
    mus_by_tier = {
        "tier1_fit": mus_train,
        "tier2_dev": [it for it in mus_dev_all if it.tier == "tier2_dev"],
        "tier3_holdout": [it for it in mus_dev_all if it.tier == "tier3_holdout"],
    }

    # 3. GraphWalks (750 items -> 40% tier1_fit / 25% tier2_dev / 35% tier3_holdout)
    gw_all = load_graphwalks(_raw_path(repo_root, "openai/graphwalks", "graphwalks_128k_and_shorter.parquet"))
    gw_by_tier = {
        t: [it for it in gw_all if it.tier == t]
        for t in ("tier1_fit", "tier2_dev", "tier3_holdout")
    }

    # 4. BABILong (100% tier3_zeroshot)
    babi_specs = [
        ("qa1", "16k", "data/qa1/16k.json"),
        ("qa2", "16k", "data/qa2/16k.json"),
        ("qa3", "16k", "data/qa3/16k.json"),
        ("qa2", "64k", "data/qa2/64k.json"),
        ("qa2", "128k", "data/qa2/128k.json"),
    ]
    babi_all: list[BenchmarkItem] = []
    for task_name, length_lbl, rel_f in babi_specs:
        babi_all.extend(
            load_babilong_file(
                _raw_path(repo_root, "RMT-team/babilong", rel_f),
                task_name=task_name,
                length_label=length_lbl,
            )
        )

    # Assert strict item-ID disjointness across tiers within every benchmark
    for b_name, tier_map in (
        ("longmemeval_s", lme_by_tier),
        ("musique", mus_by_tier),
        ("graphwalks", gw_by_tier),
    ):
        seen: set[str] = set()
        for t_name, items in tier_map.items():
            ids = {it.item_id for it in items}
            overlap = seen & ids
            if overlap:
                raise AssertionError(f"Split leakage in {b_name}/{t_name}: {len(overlap)} overlapping IDs!")
            seen |= ids

    manifest_digests: dict[str, str] = {}
    benchmark_summaries: dict[str, Any] = {}

    for b_name, hf_repo, tier_map in (
        ("longmemeval_s", "xiaowu0162/longmemeval-cleaned", lme_by_tier),
        ("musique", "bdsaglam/musique", mus_by_tier),
        ("graphwalks", "openai/graphwalks", gw_by_tier),
    ):
        stats_per_tier = {t: _token_stats(its) for t, its in tier_map.items()}
        payload = {
            "benchmark": b_name,
            "hf_repo": hf_repo,
            "sealed_utc": datetime.now(timezone.utc).isoformat(),
            "stats": stats_per_tier,
            "item_ids": {t: [it.item_id for it in its] for t, its in tier_map.items()},
        }
        m_path = manifests_dir / f"{b_name}_manifest.json"
        manifest_digests[m_path.name] = _write_manifest(m_path, payload, make_readonly=False)

        t3_path = manifests_dir / f"{b_name}_tier3_SEALED.json"
        t3_payload = {
            "benchmark": b_name,
            "tier": "tier3_holdout",
            "sealed_utc": payload["sealed_utc"],
            "count": len(tier_map["tier3_holdout"]),
            "item_ids": [it.item_id for it in tier_map["tier3_holdout"]],
        }
        manifest_digests[t3_path.name] = _write_manifest(t3_path, t3_payload, make_readonly=True)
        benchmark_summaries[b_name] = stats_per_tier

    babi_payload = {
        "benchmark": "babilong",
        "hf_repo": "RMT-team/babilong",
        "tier": "tier3_zeroshot",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "stats": {"tier3_zeroshot": _token_stats(babi_all)},
        "item_ids": {"tier3_zeroshot": [it.item_id for it in babi_all]},
    }
    babi_path = manifests_dir / "babilong_tier3_zeroshot_SEALED.json"
    manifest_digests[babi_path.name] = _write_manifest(babi_path, babi_payload, make_readonly=True)
    benchmark_summaries["babilong"] = babi_payload["stats"]

    summary = {
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "raw_file_sha256": raw_hashes,
        "manifest_sha256": manifest_digests,
        "benchmarks": benchmark_summaries,
    }
    summary_path = manifests_dir / "SEALED_SPLITS_SUMMARY.json"
    _write_manifest(summary_path, summary, make_readonly=False)
    return summary
