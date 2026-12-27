"""Unit tests for canonical <SILENT/> parsing, Hot-Shard APC prefix preservation, scorers, and TraceStore."""

from __future__ import annotations

from pathlib import Path

import pytest

from quiet_swarm.protocol import (
    HotShardAPCPromptBuilder,
    SILENT_TOKEN,
    build_board,
    detect_premature_guess,
    extract_final_answer,
    parse_agent_message,
)
from quiet_swarm.schemas import AgentAnswer, AgentMessage, RolloutRecord, SilenceStatus
from quiet_swarm.telemetry.metrics import (
    compute_silence_confusion,
    exact_match,
    score_graphwalks_set,
    score_qa_prediction,
    summarize_rollouts,
    token_f1,
)
from quiet_swarm.telemetry.stats import paired_bootstrap_ci
from quiet_swarm.telemetry.trace_store import TraceStore


def test_parse_strict_vs_leaky_silent() -> None:
    st, txt, fmt_ok, toks = parse_agent_message("  <SILENT/> \n", gen_tokens=1)
    assert st == SilenceStatus.STRICT_SILENT
    assert txt == ""
    assert fmt_ok is True
    assert toks == 0

    st2, txt2, fmt_ok2, toks2 = parse_agent_message("<SILENT/> I found nothing in my shard.", gen_tokens=9)
    assert st2 == SilenceStatus.LEAKY_SILENT
    assert fmt_ok2 is False
    assert "found nothing" in txt2
    assert toks2 > 0

    st3, txt3, fmt_ok3, toks3 = parse_agent_message("Fact: Alice moved to Paris in 2019.", gen_tokens=10)
    assert st3 == SilenceStatus.ACTIVE_SPEECH
    assert fmt_ok3 is True
    assert toks3 == 10
    assert txt3.startswith("Fact:")


def test_build_board_strips_strict_silent_to_zero_tokens() -> None:
    msgs = [
        AgentMessage(0, 0, SILENT_TOKEN, "", SilenceStatus.STRICT_SILENT, True, 1, 0, oracle_has_evidence=False),
        AgentMessage(0, 1, "Alice joined in 2019.", "Alice joined in 2019.", SilenceStatus.ACTIVE_SPEECH, True, 6, 6, oracle_has_evidence=True),
        AgentMessage(0, 2, SILENT_TOKEN, "", SilenceStatus.STRICT_SILENT, True, 1, 0, oracle_has_evidence=False),
        AgentMessage(0, 3, "No clue here.", "No clue here.", SilenceStatus.ACTIVE_SPEECH, True, 4, 4, oracle_has_evidence=False),
    ]
    board = build_board(msgs, round_idx=0)
    assert board.active_agents == 2
    assert board.strict_silent_agents == 2
    assert "[Agent 0]" not in board.rendered_text
    assert "[Agent 2]" not in board.rendered_text
    assert "[Agent 1]: Alice joined in 2019." in board.rendered_text
    assert 0.0 < board.board_signal_density < 1.0


def test_hot_shard_apc_prefix_invariant() -> None:
    r1 = HotShardAPCPromptBuilder.round1_messages(
        system_prompt="SYS",
        shard_text="PRIVATE_SHARD_CONTENT_XYZ",
        question="Who founded Acme?",
        round_directive="Share facts or <SILENT/>.",
        agent_idx=3,
        total_agents=16,
    )
    r2_next = HotShardAPCPromptBuilder.next_round_continuation_messages(
        r1,
        own_prior_emission="<SILENT/>",
        board_text="[Agent 1]: Acme was founded by Bob.",
        round_directive="Post follow-up or <SILENT/>.",
        next_round_idx=1,
    )
    ans_turns = HotShardAPCPromptBuilder.answer_continuation_messages(
        r2_next,
        own_last_emission="<SILENT/>",
        board_text="[Agent 1]: Acme was founded by Bob.",
        question="Who founded Acme?",
    )
    # Exact prefix identity guarantees 100% vLLM APC KV-cache hit on [System, Shard_k]
    assert r2_next[:2] == r1
    assert ans_turns[:4] == r2_next
    assert ans_turns[:2] == r1


def test_deterministic_scorers_and_format_decoupling() -> None:
    assert token_f1("The Paris, France!", "paris france") == pytest.approx(1.0)
    assert exact_match("An Apple", "apple") == 1.0

    f1, em = score_qa_prediction("NYC", ["New York City", "NYC"], answerable=True)
    assert f1 == 1.0 and em == 1.0

    f1_u, em_u = score_qa_prediction("<UNANSWERABLE/>", ["unused"], answerable=False)
    assert f1_u == 1.0 and em_u == 1.0

    sf1, sem = score_graphwalks_set("node_a, node_c", ["node_c", "node_a"])
    assert sf1 == 1.0 and sem == 1.0
    sf1_p, sem_p = score_graphwalks_set("node_a, node_b", ["node_a", "node_c"])
    assert sf1_p == pytest.approx(0.5) and sem_p == 0.0

    ans, ok = extract_final_answer("Reasoning... <ANSWER>Paris</ANSWER>")
    assert ans == "Paris" and ok is True
    ans2, ok2 = extract_final_answer("Final Answer: Paris")
    assert ans2 == "Paris" and ok2 is False

    assert detect_premature_guess("I think the answer is Paris.", oracle_has_evidence=False) is True
    assert detect_premature_guess("I think the answer is Paris.", oracle_has_evidence=True) is False
    assert detect_premature_guess("<SILENT/>", oracle_has_evidence=False) is False


def test_trace_store_and_paired_stats(tmp_path: Path) -> None:
    db_path = tmp_path / "traces.sqlite"
    jsonl_path = tmp_path / "traces.jsonl"
    msgs = [
        AgentMessage(0, 0, "<SILENT/>", "", SilenceStatus.STRICT_SILENT, True, 1, 0, 0.92, 0, 400, 12.0, False, False),
        AgentMessage(0, 1, "Fact A", "Fact A", SilenceStatus.ACTIVE_SPEECH, True, 4, 4, 0.05, 0, 400, 35.0, True, False),
    ]
    ans = [
        AgentAnswer(0, "all_g", "<ANSWER>A</ANSWER>", "A", True, 5, 400, 30, 18.0, 1.0, 1.0),
        AgentAnswer(1, "all_g", "<ANSWER>A</ANSWER>", "A", True, 5, 400, 30, 21.0, 1.0, 1.0),
    ]
    conf = compute_silence_confusion(msgs)
    assert conf["true_silence_rate"] == 1.0
    assert conf["false_silence_rate"] == 0.0

    rec = RolloutRecord(
        run_id="r0",
        benchmark="musique",
        tier="tier2_dev",
        item_id="q1",
        category="2hop",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        policy_name="B1_prompt_silence",
        g_agents=2,
        num_rounds=1,
        reader_mode="all_g",
        messages=msgs,
        answers=ans,
        round_barrier_ms=[35.0],
        answer_barrier_ms=21.0,
        mean_f1=1.0,
        mean_em=1.0,
        format_pass_rate=1.0,
        solved_given_format_f1=1.0,
        true_silence_rate=1.0,
        false_silence_rate=0.0,
        premature_guess_rate=0.0,
        board_tokens_total=4,
        board_signal_density=1.0,
        total_cached_prefill_tokens=800,
        total_uncached_prefill_tokens=860,
        total_decode_tokens=15,
    )
    with TraceStore(db_path, jsonl_path) as store:
        pk = store.append(rec)
        assert pk == 1
        rows = store.query("SELECT benchmark, policy_name, mean_f1 FROM rollouts")
        assert len(rows) == 1 and rows[0]["mean_f1"] == 1.0
        with pytest.raises(ValueError):
            store.query("DROP TABLE rollouts")

    assert jsonl_path.exists()
    summary = summarize_rollouts([rec])
    assert summary["apc_prefix_hit_rate"] == pytest.approx(800 / 1660)

    comp = paired_bootstrap_ci([0, 0, 0, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0, 1, 1], n_resamples=2000)
    assert comp.delta_b_minus_a > 0.5
    assert comp.mcnemar_exact_p is not None and comp.mcnemar_exact_p < 0.05
