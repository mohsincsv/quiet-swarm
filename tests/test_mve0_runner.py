"""Unit tests for baseline payload generation, split isolation, gate calibration, and trace ingestion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quiet_swarm.protocol import extract_final_answer
from quiet_swarm.runners.mve0 import (
    build_mve0_lean_payloads,
    calibrate_and_build_gate_replay,
    ingest_and_analyze_mve0,
)
from quiet_swarm.telemetry.metrics import score_graphwalks_set

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_graphwalks_answer_tag_extraction_and_scoring() -> None:
    ext, ok = extract_final_answer("<ANSWER>1679091c5a, c9f0f895fb</ANSWER>")
    assert ok is True
    sf1, sem = score_graphwalks_set(ext, ["c9f0f895fb", "1679091c5a"])
    assert sf1 == 1.0 and sem == 1.0

    ext_empty, ok_empty = extract_final_answer("<ANSWER>[]</ANSWER>")
    assert ok_empty is True
    sf1_e, sem_e = score_graphwalks_set(ext_empty, [])
    assert sf1_e == 1.0 and sem_e == 1.0


def test_mve0_payload_generation_zero_tier3_leakage() -> None:
    if not (REPO_ROOT / "data" / "raw_cache" / "bdsaglam__musique" / "musique_full_v1.0_dev.jsonl").exists():
        pytest.skip("Raw benchmark cache not present")
    meta = build_mve0_lean_payloads(REPO_ROOT)
    assert meta["smoke_tasks"] == 2
    assert meta["tier1_calibration_tasks"] == 30
    assert meta["tier2_dev_tasks"] > 300

    seen_answerable_false = False
    with Path(meta["main_path"]).open("r", encoding="utf-8") as fh:
        for line in fh:
            t = json.loads(line)
            assert t["tier"] in {"tier1_fit", "tier2_dev"}
            if t["benchmark"] == "musique" and t["answerable"] is False:
                seen_answerable_false = True
                assert t["allow_unanswerable_prompt"] is True
    assert seen_answerable_false is True


def test_mve0_local_mock_calibration_and_ingestion(tmp_path: Path) -> None:
    # Synthesize 4 mock Modal output lines (2 tier1_fit + 2 tier2_dev) to test full SQLite + plot + audit pack pipeline
    raw_main = tmp_path / "mock_main.jsonl"
    raw_gates = tmp_path / "mock_gates.jsonl"
    replay_payload = tmp_path / "replay_payload.jsonl"

    def _rec(tier: str, pol: str, item_id: str, ans_txt: str, ev_raw: str, dist_raw: str, ev_p0: float, dist_p0: float) -> dict:
        return {
            "task_id": f"{tier}__{pol}__{item_id}",
            "task_meta": {
                "task_id": f"{tier}__{pol}__{item_id}",
                "benchmark": "musique",
                "tier": tier,
                "item_id": item_id,
                "category": "2hop",
                "policy_name": pol,
                "g_agents": 4,
                "num_rounds": 1,
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "answers_gold": ["Paris"],
                "answerable": True,
                "allow_unanswerable_prompt": True,
            },
            "question": "Where was Alice born?",
            "board_text": f"[Agent 0]: {ev_raw}",
            "round_barriers_ms": [120.0],
            "messages": [
                {"round_idx": 0, "agent_idx": 0, "raw_text": ev_raw, "silent_prob_step0": ev_p0, "oracle_has_evidence": True, "oracle_hop_indices": [0], "gen_tokens": 8, "cached_prefill_tokens": 0, "uncached_prefill_tokens": 300, "latency_ms": 110.0},
                {"round_idx": 0, "agent_idx": 1, "raw_text": dist_raw, "silent_prob_step0": dist_p0, "oracle_has_evidence": False, "oracle_hop_indices": [], "gen_tokens": 10, "cached_prefill_tokens": 0, "uncached_prefill_tokens": 300, "latency_ms": 120.0},
            ],
            "all_g_barrier_ms": 80.0,
            "all_g_answers": [
                {"agent_idx": 0, "raw_text": ans_txt, "gen_tokens": 5, "cached_prefill_tokens": 280, "uncached_prefill_tokens": 60, "latency_ms": 75.0},
                {"agent_idx": 1, "raw_text": ans_txt, "gen_tokens": 5, "cached_prefill_tokens": 280, "uncached_prefill_tokens": 60, "latency_ms": 80.0},
            ],
            "one_reader_barrier_ms": 40.0,
            "one_reader_answer": {"agent_idx": 0, "raw_text": ans_txt, "gen_tokens": 5, "cached_prefill_tokens": 0, "uncached_prefill_tokens": 80, "latency_ms": 40.0},
        }

    mock_lines = [
        _rec("tier1_fit", "B1_prompt_silence", "t1_1", "<ANSWER>Paris</ANSWER>", "Alice was born in Paris.", "<SILENT/>", 0.05, 0.90),
        _rec("tier2_dev", "B0_vanilla_broadcast", "t2_1", "<ANSWER>Paris</ANSWER>", "Alice was born in Paris.", "Nothing useful here, maybe London?", 0.01, 0.10),
        _rec("tier2_dev", "B1_prompt_silence", "t2_1", "<ANSWER>Paris</ANSWER>", "Alice was born in Paris.", "<SILENT/>", 0.04, 0.92),
    ]
    raw_main.write_text("\n".join(json.dumps(x) for x in mock_lines) + "\n", encoding="utf-8")

    cal = calibrate_and_build_gate_replay(raw_main, replay_payload)
    assert cal["n_tier1_messages"] == 2
    assert cal["n_tier2_gate_replay_tasks"] == 4  # 1 B2 + 3 B0-derived gates

    # Mock gate replay answers
    gate_outs = []
    for line in replay_payload.read_text(encoding="utf-8").splitlines():
        t = json.loads(line)
        gate_outs.append(
            {
                "task_id": t["task_id"],
                "task_meta": t["task_meta"],
                "gate_stats": t["gate_stats"],
                "one_reader_barrier_ms": 35.0,
                "one_reader_answer": {"agent_idx": 0, "raw_text": "<ANSWER>Paris</ANSWER>", "gen_tokens": 5, "cached_prefill_tokens": 0, "uncached_prefill_tokens": 50, "latency_ms": 35.0},
            }
        )
    raw_gates.write_text("\n".join(json.dumps(x) for x in gate_outs) + "\n", encoding="utf-8")

    summary = ingest_and_analyze_mve0(tmp_path, raw_main, raw_gates, run_id="mock_mve0")
    assert summary["kill_bar_check"]["evaluated"] is True
    assert (tmp_path / "artifacts" / "mock_mve0.sqlite").exists()
    assert (tmp_path / "artifacts" / "mock_mve0_raw_transcript_audit_pack.md").exists()
    assert (tmp_path / "artifacts" / "plots" / "mock_mve0_scaling_pareto.png").exists()
