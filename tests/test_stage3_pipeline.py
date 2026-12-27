"""Unit tests for cross-model holdout and BABILong G=128 payload generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quiet_swarm.runners.stage3 import build_stage3_payloads

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stage3_tier3_zero_leakage_unique_ids_and_babilong_g128() -> None:
    if not (REPO_ROOT / "data" / "raw_cache" / "RMT-team__babilong" / "data" / "qa2" / "128k.json").exists():
        pytest.skip("Raw benchmark cache not present")
    if not (REPO_ROOT / "checkpoints" / "ckpt_02_stage2" / "checkpoint_manifest.json").exists():
        pytest.skip("Prior checkpoint manifest not present")

    meta = build_stage3_payloads(REPO_ROOT, variant="full")
    assert meta["n_eval_tasks_per_model"] == 1364

    seen_ids: set[str] = set()
    babi_g128_pols: set[str] = set()
    benches: set[str] = set()
    with Path(meta["eval_path"]).open("r", encoding="utf-8") as fh:
        for ln in fh:
            t = json.loads(ln)
            assert t["tier"] in {"tier3_holdout", "tier3_zeroshot"}, f"Leakage: {t['tier']}"
            tid = str(t["task_id"])
            assert tid not in seen_ids, f"Duplicate task_id: {tid}"
            seen_ids.add(tid)
            benches.add(t["benchmark"])
            if t["benchmark"] == "babilong" and int(t["g_agents"]) == 128:
                babi_g128_pols.add(t["policy_name"])

    assert len(seen_ids) == 1364
    assert {"musique_ans", "musique_abstention", "graphwalks", "longmemeval_s", "babilong"} <= benches
    # Both natural and extractive prompts evaluated at G=128 stress ceiling
    assert {"B0_vanilla_broadcast", "B1b_balanced_silence", "B1_rl_como_loo", "C2_rl_aodr_v2", "B1_babilong_extractive_como", "C2_rl_aodr_v2_extractive"} == babi_g128_pols

    prop = json.loads(Path(meta["cost_proposal_path"]).read_text(encoding="utf-8"))
    assert prop["option_a_full_high_n_recommended"]["projected_cumulative_total_usd"] <= 28.0
    assert prop["option_b_lean"]["projected_cumulative_total_usd"] <= 24.0
