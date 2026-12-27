"""Unit tests for training payload isolation, batch TraceStore ingestion, and cost estimation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from quiet_swarm.baselines.prompts import (
    EXTRACTIVE_COMO_BABILONG,
    PROMPT_SILENCE,
    TWO_PHASE_SPARSE_HEADER,
)
from quiet_swarm.protocol import extract_final_answer
from quiet_swarm.runners.stage2 import build_stage2_payloads
from quiet_swarm.schemas import AgentAnswer, AgentMessage, RolloutRecord, SilenceStatus
from quiet_swarm.telemetry.trace_store import TraceStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_prompts_contain_zero_backticks_around_silent_token() -> None:
    for spec in (PROMPT_SILENCE, TWO_PHASE_SPARSE_HEADER, EXTRACTIVE_COMO_BABILONG):
        assert "`<SILENT/>`" not in spec.round1_directive
        assert "`<SILENT/>`" not in spec.followup_round_directive
        assert "<SILENT/>" in spec.round1_directive


def test_truncated_answer_tag_extracts_cleanly_with_strict_false() -> None:
    ans, fmt_ok = extract_final_answer("<ANSWER>Here is a long meal prep answer that got cut off")
    assert ans.startswith("Here is a long meal prep")
    assert fmt_ok is False


def test_trace_store_append_many_fast_and_exact(tmp_path: Path) -> None:
    recs = [
        RolloutRecord(
            run_id="batch_t",
            benchmark="musique_ans",
            tier="tier2_dev",
            item_id=f"q_{i}",
            category="2hop",
            model_id="Qwen/Qwen2.5-7B-Instruct",
            policy_name="C_rl_aodr",
            g_agents=4,
            num_rounds=1,
            reader_mode="all_g",
            messages=[
                AgentMessage(0, 0, "<SILENT/>", "", SilenceStatus.STRICT_SILENT, True, 5, 0, oracle_has_evidence=False),
                AgentMessage(0, 1, "Fact", "Fact", SilenceStatus.ACTIVE_SPEECH, True, 3, 3, oracle_has_evidence=True),
            ],
            answers=[AgentAnswer(0, "all_g", "<ANSWER>X</ANSWER>", "X", True, 5, 100, 20, 10.0, 1.0, 1.0)],
            round_barrier_ms=[15.0],
            answer_barrier_ms=10.0,
            mean_f1=1.0,
            mean_em=1.0,
            format_pass_rate=1.0,
            solved_given_format_f1=1.0,
            true_silence_rate=1.0,
            false_silence_rate=0.0,
            premature_guess_rate=0.0,
            board_tokens_total=3,
            board_signal_density=1.0,
            total_cached_prefill_tokens=100,
            total_uncached_prefill_tokens=120,
            total_decode_tokens=13,
        )
        for i in range(100)
    ]
    t0 = time.perf_counter()
    with TraceStore(tmp_path / "fast.sqlite", tmp_path / "fast.jsonl") as st:
        n = st.append_many(recs)
        assert n == 100
        rows = st.query("SELECT COUNT(*) AS c FROM rollouts")
        assert rows[0]["c"] == 100
        mrows = st.query("SELECT COUNT(*) AS c FROM messages")
        assert mrows[0]["c"] == 200
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0


def test_stage2_payloads_zero_tier2_tier3_or_ood_leakage() -> None:
    if not (REPO_ROOT / "data" / "raw_cache" / "bdsaglam__musique" / "musique_ans_v1.0_train.jsonl").exists():
        pytest.skip("Raw benchmark cache not present")
    meta = build_stage2_payloads(REPO_ROOT)
    assert meta["n_train_queries"] == 240
    assert meta["n_eval_tasks"] > 1000

    # Strictly ZERO tier2_dev, tier3_holdout, longmemeval_s, or babilong in training!
    with Path(meta["train_path"]).open("r", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            assert r["tier"] == "tier1_fit"
            assert r["benchmark"] in {"musique", "graphwalks"}

    with Path(meta["eval_path"]).open("r", encoding="utf-8") as fh:
        seen_mus_ans_no_unans = False
        for line in fh:
            t = json.loads(line)
            assert t["tier"] == "tier2_dev"
            if t["benchmark"] == "musique_ans":
                assert t["allow_unanswerable_prompt"] is False
                seen_mus_ans_no_unans = True
        assert seen_mus_ans_no_unans is True

    prop = json.loads(Path(meta["cost_proposal_path"]).read_text(encoding="utf-8"))
    assert prop["option_a_full_60step_recommended"]["projected_cumulative_after_stage2_usd"] < 28.0
