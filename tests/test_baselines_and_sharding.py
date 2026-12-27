"""Unit tests for deterministic sharding, zero-training gates, and bottom-up Modal cost modeling."""

from __future__ import annotations

from quiet_swarm.baselines.gates import (
    apply_bm25_gate,
    apply_logprob_silence_gate,
    apply_max_token_cap,
    sweep_logprob_tau_curve,
    top_k_substrate_route,
)
from quiet_swarm.benchmarks.sharding import assign_deterministic_tier, shard_benchmark_item
from quiet_swarm.cost_model import estimate_eval_workload, summarize_stage_budget
from quiet_swarm.schemas import AgentMessage, BenchmarkItem, ContextUnit, SilenceStatus


def test_tier_assignment_deterministic_and_disjoint() -> None:
    tiers = [assign_deterministic_tier("longmemeval", f"q_{i}") for i in range(200)]
    tiers_repeat = [assign_deterministic_tier("longmemeval", f"q_{i}") for i in range(200)]
    assert tiers == tiers_repeat
    assert set(tiers) == {"tier1_fit", "tier2_dev", "tier3_holdout"}


def test_sharding_scales_cleanly_without_position_bias() -> None:
    units = [
        ContextUnit(f"p{i}", f"Paragraph {i} contains details about topic {i}.", is_evidence=(i in {2, 7}), hop_index=(0 if i == 2 else (1 if i == 7 else None)))
        for i in range(20)
    ]
    pool = [ContextUnit(f"pool_{i}", f"Extra unrelated wikipedia text {i}.", is_evidence=False) for i in range(80)]
    item = BenchmarkItem("musique", "m_101", "tier2_dev", "Who founded X?", ["Alice"], units=units, oracle_unit_ids=["p2", "p7"])

    for g in (4, 8, 16, 32, 64):
        shards = shard_benchmark_item(item, g, distractor_pool=pool)
        assert len(shards) == g
        ev_shards = [s for s in shards if s.oracle_has_evidence]
        assert 1 <= len(ev_shards) <= 2
        # Deterministic across repeated calls
        shards2 = shard_benchmark_item(item, g, distractor_pool=pool)
        assert [s.unit_ids for s in shards] == [s.unit_ids for s in shards2]


def test_gates_and_tau_pareto_sweep() -> None:
    msgs = [
        AgentMessage(0, 0, "Alice born 1974", "Alice born 1974", SilenceStatus.ACTIVE_SPEECH, True, 4, 4, silent_prob_step0=0.05, oracle_has_evidence=True),
        AgentMessage(0, 1, "Unrelated weather talk", "Unrelated weather talk", SilenceStatus.ACTIVE_SPEECH, True, 4, 4, silent_prob_step0=0.72, oracle_has_evidence=False),
        AgentMessage(0, 2, "More noise about sports", "More noise about sports", SilenceStatus.ACTIVE_SPEECH, True, 5, 5, silent_prob_step0=0.88, oracle_has_evidence=False),
    ]
    g_lp = apply_logprob_silence_gate(msgs, tau=0.50)
    assert g_lp[0].silence_status == SilenceStatus.ACTIVE_SPEECH
    assert g_lp[1].silence_status == SilenceStatus.STRICT_SILENT
    assert g_lp[2].silence_status == SilenceStatus.STRICT_SILENT

    curve = sweep_logprob_tau_curve(msgs, taus=[0.1, 0.5, 0.9])
    mid = [p for p in curve if p.tau == 0.5][0]
    assert mid.true_silence_rate == 1.0 and mid.false_silence_rate == 0.0

    g_bm25 = apply_bm25_gate(msgs, query="When was Alice born?", min_score=0.3)
    assert g_bm25[0].silence_status == SilenceStatus.ACTIVE_SPEECH
    assert g_bm25[1].silence_status == SilenceStatus.STRICT_SILENT

    g_cap = apply_max_token_cap(msgs, max_tokens=2)
    assert all(m.board_tokens <= 2 for m in g_cap)

    g_topk = top_k_substrate_route(msgs, query="When was Alice born?", top_k=1)
    assert sum(1 for m in g_topk if m.silence_status != SilenceStatus.STRICT_SILENT) == 1


def test_modal_cost_model_sanity() -> None:
    w1 = estimate_eval_workload(
        label="musique_g16",
        gpu_type="H100",
        n_queries=40,
        g_agents=16,
        n_policies=4,
        avg_doc_tokens=3000.0,
        expected_active_frac=0.5,
    )
    assert w1.est_runtime_minutes > 0
    assert 0.0 < w1.est_usd < 5.0
    summary = summarize_stage_budget([w1], gpu_type="H100", hard_cap_usd=35.0)
    assert summary["within_cap"] is True
