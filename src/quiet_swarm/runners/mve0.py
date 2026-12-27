"""Baseline silence falsification payload builder, gate calibrator, and trace analyzer."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from quiet_swarm.baselines.gates import (
    apply_bm25_gate,
    apply_logprob_silence_gate,
    apply_max_token_cap,
    bm25_query_score,
    top_k_substrate_route,
)
from quiet_swarm.baselines.prompts import (
    PROMPT_SILENCE,
    TWO_PHASE_SPARSE_HEADER,
    VANILLA_BROADCAST,
    PolicyPromptSpec,
)
from quiet_swarm.benchmarks.graphwalks import load_graphwalks
from quiet_swarm.benchmarks.longmemeval import load_longmemeval_s
from quiet_swarm.benchmarks.musique import load_musique_split
from quiet_swarm.benchmarks.sharding import shard_benchmark_item
from quiet_swarm.protocol import (
    build_board,
    detect_premature_guess,
    extract_final_answer,
    parse_agent_message,
)
from quiet_swarm.schemas import (
    AgentAnswer,
    AgentMessage,
    BenchmarkItem,
    ContextUnit,
    RolloutRecord,
    SilenceStatus,
)
from quiet_swarm.telemetry.metrics import (
    compute_silence_confusion,
    score_graphwalks_set,
    score_qa_prediction,
    summarize_rollouts,
)
from quiet_swarm.telemetry.stats import paired_bootstrap_ci
from quiet_swarm.telemetry.trace_store import TraceStore


def _hash_order(item: BenchmarkItem, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{item.benchmark}:{item.item_id}".encode("utf-8")).hexdigest()


def _stratified_select(items: list[BenchmarkItem], target_n: int, salt: str) -> list[BenchmarkItem]:
    """Deterministic category-stratified selection (strictly within the provided tier!)."""
    if len(items) <= target_n:
        return sorted(items, key=lambda x: _hash_order(x, salt))
    by_cat: dict[str, list[BenchmarkItem]] = defaultdict(list)
    for it in items:
        by_cat[it.category].append(it)
    for cat in by_cat:
        by_cat[cat].sort(key=lambda x: _hash_order(x, salt))

    selected: list[BenchmarkItem] = []
    cats = sorted(by_cat)
    # Round-robin across categories for balanced representation
    idx = 0
    while len(selected) < target_n:
        added = False
        for cat in cats:
            if idx < len(by_cat[cat]) and len(selected) < target_n:
                selected.append(by_cat[cat][idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def _make_task_dict(
    item: BenchmarkItem,
    policy: PolicyPromptSpec,
    g_agents: int,
    num_rounds: int,
    *,
    allow_unanswerable_prompt: bool,
    distractor_pool: list[ContextUnit] | None = None,
) -> dict[str, Any]:
    shards = shard_benchmark_item(item, g_agents, distractor_pool=distractor_pool)
    task_id = f"{item.tier}__{item.benchmark}__{item.item_id}__G{g_agents}__T{num_rounds}__{policy.name}"
    return {
        "task_id": task_id,
        "benchmark": item.benchmark,
        "tier": item.tier,
        "item_id": item.item_id,
        "category": item.category,
        "policy_name": policy.name,
        "g_agents": g_agents,
        "num_rounds": num_rounds,
        "max_msg_tokens": policy.max_msg_tokens,
        "system_prompt": policy.system_prompt,
        "round1_directive": policy.round1_directive,
        "followup_round_directive": policy.followup_round_directive,
        "question": item.question,
        "answers": item.answers,
        "answerable": item.answerable,
        "allow_unanswerable_prompt": allow_unanswerable_prompt,
        "shards": [
            {
                "shard_idx": s.shard_idx,
                "unit_ids": s.unit_ids,
                "text": s.text,
                "oracle_has_evidence": s.oracle_has_evidence,
                "oracle_hop_indices": s.oracle_hop_indices,
                "approx_tokens": s.approx_tokens,
            }
            for s in shards
        ],
    }


def _build_musique_distractor_pool(items: list[BenchmarkItem], max_units: int = 400) -> list[ContextUnit]:
    """Pool strictly non-evidence paragraphs from the SAME tier for G=32,64 scaling."""
    pool: list[ContextUnit] = []
    for it in items:
        for u in it.units:
            if not u.is_evidence:
                pool.append(u)
                if len(pool) >= max_units:
                    return pool
    return pool


def build_mve0_lean_payloads(repo_root: Path) -> dict[str, Any]:
    """Build deterministic baseline evaluation JSONL payloads over fit and dev splits."""
    raw = repo_root / "data" / "raw_cache"
    out_dir = repo_root / "artifacts" / "mve0_payloads"
    out_dir.mkdir(parents=True, exist_ok=True)

    mus_fit = load_musique_split(
        raw / "bdsaglam__musique" / "musique_ans_v1.0_train.jsonl",
        source_split="train",
        tier_filter="tier1_fit",
        max_items=600,
    )
    mus_dev = load_musique_split(
        raw / "bdsaglam__musique" / "musique_full_v1.0_dev.jsonl",
        source_split="dev",
        tier_filter="tier2_dev",
    )
    lme_dev = load_longmemeval_s(
        raw / "xiaowu0162__longmemeval-cleaned" / "longmemeval_s_cleaned.json",
        tier_filter="tier2_dev",
    )
    gw_fit = load_graphwalks(
        raw / "openai__graphwalks" / "graphwalks_128k_and_shorter.parquet",
        tier_filter="tier1_fit",
    )
    gw_dev = load_graphwalks(
        raw / "openai__graphwalks" / "graphwalks_128k_and_shorter.parquet",
        tier_filter="tier2_dev",
    )

    for seq in (mus_fit, mus_dev, lme_dev, gw_fit, gw_dev):
        assert all(it.tier in {"tier1_fit", "tier2_dev"} for it in seq), "Holdout split leakage detected"

    # Deterministic selections
    mus_fit_cal = _stratified_select(mus_fit, 20, salt="mve0_t1_cal")
    gw_fit_cal = _stratified_select(gw_fit, 10, salt="mve0_t1_cal")

    mus_dev_ans = _stratified_select([x for x in mus_dev if x.answerable], 16, salt="mve0_t2_dev")
    mus_dev_unans = _stratified_select([x for x in mus_dev if not x.answerable], 8, salt="mve0_t2_dev")
    mus_dev_sel = mus_dev_ans + mus_dev_unans  # 24 items: 16 answerable (2/3/4 hop) + 8 unanswerable
    lme_dev_sel = _stratified_select(lme_dev, 10, salt="mve0_t2_dev")
    gw_dev_sel = _stratified_select(gw_dev, 16, salt="mve0_t2_dev")

    mus_fit_pool = _build_musique_distractor_pool(mus_fit)
    mus_dev_pool = _build_musique_distractor_pool(mus_dev)

    # 1. Smoke payload (2 tasks: 1 MuSiQue answerable item at G=4 under B0 & B1)
    smoke_tasks = [
        _make_task_dict(
            mus_dev_ans[0],
            pol,
            g_agents=4,
            num_rounds=1,
            allow_unanswerable_prompt=True,
            distractor_pool=mus_dev_pool,
        )
        for pol in (VANILLA_BROADCAST, PROMPT_SILENCE)
    ]

    main_tasks: list[dict[str, Any]] = []
    for it in mus_fit_cal:
        main_tasks.append(
            _make_task_dict(it, PROMPT_SILENCE, g_agents=16, num_rounds=1, allow_unanswerable_prompt=True, distractor_pool=mus_fit_pool)
        )
    for it in gw_fit_cal:
        main_tasks.append(
            _make_task_dict(it, PROMPT_SILENCE, g_agents=16, num_rounds=2, allow_unanswerable_prompt=False)
        )

    live_policies = (VANILLA_BROADCAST, PROMPT_SILENCE, TWO_PHASE_SPARSE_HEADER)

    for g in (4, 8, 16, 32, 64):
        for pol in live_policies:
            n_rounds = 2 if pol.name == TWO_PHASE_SPARSE_HEADER.name else 1
            for it in mus_dev_sel:
                main_tasks.append(
                    _make_task_dict(
                        it,
                        pol,
                        g_agents=g,
                        num_rounds=n_rounds,
                        allow_unanswerable_prompt=True,
                        distractor_pool=mus_dev_pool,
                    )
                )

    for g in (8, 16, 32, 64):
        for pol in live_policies:
            for it in lme_dev_sel:
                main_tasks.append(
                    _make_task_dict(
                        it,
                        pol,
                        g_agents=g,
                        num_rounds=1,
                        allow_unanswerable_prompt=True,
                    )
                )

    for g in (4, 16, 32):
        for pol in live_policies:
            for it in gw_dev_sel:
                main_tasks.append(
                    _make_task_dict(
                        it,
                        pol,
                        g_agents=g,
                        num_rounds=2,
                        allow_unanswerable_prompt=False,
                    )
                )

    smoke_path = out_dir / "smoke.jsonl"
    main_path = out_dir / "main.jsonl"
    with smoke_path.open("w", encoding="utf-8") as fh:
        for t in smoke_tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    with main_path.open("w", encoding="utf-8") as fh:
        for t in main_tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    meta = {
        "smoke_path": str(smoke_path),
        "smoke_tasks": len(smoke_tasks),
        "main_path": str(main_path),
        "main_tasks": len(main_tasks),
        "tier1_calibration_tasks": len(mus_fit_cal) + len(gw_fit_cal),
        "tier2_dev_tasks": len(main_tasks) - (len(mus_fit_cal) + len(gw_fit_cal)),
        "selected_items": {
            "musique_tier1_cal": [x.item_id for x in mus_fit_cal],
            "graphwalks_tier1_cal": [x.item_id for x in gw_fit_cal],
            "musique_tier2_dev": [x.item_id for x in mus_dev_sel],
            "longmemeval_s_tier2_dev": [x.item_id for x in lme_dev_sel],
            "graphwalks_tier2_dev": [x.item_id for x in gw_dev_sel],
        },
    }
    (out_dir / "payload_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _parse_raw_messages(raw_rec: dict[str, Any]) -> list[AgentMessage]:
    out: list[AgentMessage] = []
    for m in raw_rec.get("messages", []):
        raw_text = str(m.get("raw_text", ""))
        gen_toks = int(m.get("gen_tokens", 0))
        status, board_txt, fmt_ok, board_toks = parse_agent_message(raw_text, gen_tokens=gen_toks)
        ev = bool(m.get("oracle_has_evidence", False))
        out.append(
            AgentMessage(
                round_idx=int(m.get("round_idx", 0)),
                agent_idx=int(m.get("agent_idx", 0)),
                raw_text=raw_text,
                board_text=board_txt,
                silence_status=status,
                strict_format_pass=fmt_ok,
                gen_tokens=gen_toks,
                board_tokens=board_toks,
                silent_prob_step0=m.get("silent_prob_step0"),
                cached_prefill_tokens=int(m.get("cached_prefill_tokens", 0)),
                uncached_prefill_tokens=int(m.get("uncached_prefill_tokens", 0)),
                latency_ms=float(m.get("latency_ms", 0.0)),
                oracle_has_evidence=ev,
                premature_guess=detect_premature_guess(raw_text, ev),
            )
        )
    return out


def _score_answer_item(benchmark: str, extracted: str, gold_answers: list[str], answerable: bool) -> tuple[float, float, float | None]:
    if benchmark == "graphwalks":
        sf1, sem = score_graphwalks_set(extracted, gold_answers)
        return sf1, sem, sf1
    f1, em = score_qa_prediction(extracted, gold_answers, answerable=answerable)
    return f1, em, None


def calibrate_and_build_gate_replay(
    raw_main_jsonl: Path,
    out_replay_jsonl: Path,
) -> dict[str, Any]:
    """Calibrate B2 Logprob-Gate(tau*) & B3a BM25(min_score*) strictly on tier1_fit and build tier2_dev replay."""
    records: list[dict[str, Any]] = []
    with raw_main_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))

    t1_msgs: list[AgentMessage] = []
    t1_bm25_pairs: list[tuple[float, bool]] = []
    for rec in records:
        meta = rec["task_meta"]
        if meta["tier"] != "tier1_fit":
            continue
        parsed = _parse_raw_messages(rec)
        # Use final round messages for threshold calibration
        last_r = max((m.round_idx for m in parsed), default=0)
        for m in parsed:
            if m.round_idx == last_r:
                t1_msgs.append(m)
                sc = bm25_query_score(rec.get("question", ""), m.board_text) if m.board_text else 0.0
                t1_bm25_pairs.append((sc, m.oracle_has_evidence))

    best_tau = 0.50
    best_tau_obj = -1e9
    tau_grid = [round(0.05 * i, 2) for i in range(1, 20)]
    tau_curve = []
    ev_t1 = [m for m in t1_msgs if m.oracle_has_evidence]
    non_ev_t1 = [m for m in t1_msgs if not m.oracle_has_evidence]
    for tau in tau_grid:
        gated = apply_logprob_silence_gate(t1_msgs, tau)
        g_ev = [m for m in gated if m.oracle_has_evidence]
        g_non = [m for m in gated if not m.oracle_has_evidence]
        tsr = sum(1 for m in g_non if m.silence_status == SilenceStatus.STRICT_SILENT) / max(len(non_ev_t1), 1)
        fsr = sum(1 for m in g_ev if m.silence_status == SilenceStatus.STRICT_SILENT) / max(len(ev_t1), 1)
        obj = tsr - 2.0 * fsr
        tau_curve.append({"tau": tau, "tsr": round(tsr, 4), "fsr": round(fsr, 4), "obj_tsr_minus_2fsr": round(obj, 4)})
        if obj > best_tau_obj:
            best_tau_obj = obj
            best_tau = tau

    best_bm25 = 0.30
    best_bm25_obj = -1e9
    for thr in (0.10, 0.20, 0.30, 0.45, 0.60, 0.80, 1.00):
        n_ev = sum(1 for _, ev in t1_bm25_pairs if ev)
        n_non = sum(1 for _, ev in t1_bm25_pairs if not ev)
        tsr = sum(1 for sc, ev in t1_bm25_pairs if (not ev and sc < thr)) / max(n_non, 1)
        fsr = sum(1 for sc, ev in t1_bm25_pairs if (ev and sc < thr)) / max(n_ev, 1)
        obj = tsr - 2.0 * fsr
        if obj > best_bm25_obj:
            best_bm25_obj = obj
            best_bm25 = thr

    replay_tasks: list[dict[str, Any]] = []
    for rec in records:
        meta = rec["task_meta"]
        if meta["tier"] != "tier2_dev":
            continue
        parsed = _parse_raw_messages(rec)
        last_r = max((m.round_idx for m in parsed), default=0)
        last_msgs = [m for m in parsed if m.round_idx == last_r]
        question = rec.get("question", "")

        variants: list[tuple[str, list[AgentMessage]]] = []
        if meta["policy_name"] == PROMPT_SILENCE.name:
            variants.append((f"B2_logprob_gate_tau{best_tau:.2f}", apply_logprob_silence_gate(last_msgs, best_tau)))
        elif meta["policy_name"] == VANILLA_BROADCAST.name:
            variants.append((f"B3a_bm25_gate_{best_bm25:.2f}", apply_bm25_gate(last_msgs, question, min_score=best_bm25)))
            variants.append(("B3b_maxtok24_cap", apply_max_token_cap(last_msgs, max_tokens=24)))
            variants.append(("A2_topk4_router", top_k_substrate_route(last_msgs, question, top_k=4)))

        for gate_policy_name, g_msgs in variants:
            board = build_board(g_msgs, round_idx=last_r)
            conf = compute_silence_confusion(g_msgs)
            tid = f"gate__{meta['benchmark']}__{meta['item_id']}__G{meta['g_agents']}__{gate_policy_name}"
            replay_tasks.append(
                {
                    "task_id": tid,
                    "system_prompt": PROMPT_SILENCE.system_prompt,
                    "question": question,
                    "board_text": board.rendered_text,
                    "allow_unanswerable_prompt": bool(meta.get("allow_unanswerable_prompt", False)),
                    "task_meta": {
                        **meta,
                        "task_id": tid,
                        "policy_name": gate_policy_name,
                        "source_policy": meta["policy_name"],
                    },
                    "gate_stats": {
                        "board_tokens": board.board_tokens,
                        "board_signal_density": board.board_signal_density,
                        "active_agents": board.active_agents,
                        "strict_silent_agents": board.strict_silent_agents,
                        "true_silence_rate": conf["true_silence_rate"],
                        "false_silence_rate": conf["false_silence_rate"],
                        "premature_guess_rate": conf["premature_guess_rate"],
                    },
                }
            )

    out_replay_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_replay_jsonl.open("w", encoding="utf-8") as fh:
        for t in replay_tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    cal_info = {
        "n_tier1_messages": len(t1_msgs),
        "best_tau_logprob": best_tau,
        "best_tau_obj": round(best_tau_obj, 4),
        "best_bm25_min_score": best_bm25,
        "best_bm25_obj": round(best_bm25_obj, 4),
        "tau_curve_tier1": tau_curve,
        "n_tier2_gate_replay_tasks": len(replay_tasks),
    }
    (out_replay_jsonl.parent / "tier1_gate_calibration.json").write_text(json.dumps(cal_info, indent=2), encoding="utf-8")
    return cal_info


def ingest_and_analyze_mve0(
    repo_root: Path,
    raw_main_jsonl: Path,
    raw_gates_jsonl: Path | None = None,
    *,
    run_id: str = "mve0_qwen25_7b",
) -> dict[str, Any]:
    """Ingest raw Modal outputs into SQLite+JSONL TraceStore, run stats, build audit pack & plots."""
    art_dir = repo_root / "artifacts"
    db_path = art_dir / f"{run_id}.sqlite"
    jsonl_path = art_dir / f"{run_id}.jsonl"
    if db_path.exists():
        db_path.unlink()
    if jsonl_path.exists():
        jsonl_path.unlink()

    all_records: list[RolloutRecord] = []
    hop_silence_buckets: dict[tuple[str, str, int], list[bool]] = defaultdict(list)
    raw_by_key: dict[tuple[str, str, int, str], dict[str, Any]] = {}

    with TraceStore(db_path, jsonl_path) as store:
        with raw_main_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                raw = json.loads(line)
                meta = raw["task_meta"]
                msgs = _parse_raw_messages(raw)
                last_r = max((m.round_idx for m in msgs), default=0)
                last_r_msgs = [m for m in msgs if m.round_idx == last_r]
                board = build_board(last_r_msgs, round_idx=last_r)
                conf = compute_silence_confusion(last_r_msgs)

                # Track hop-stratified False Silence Rate on evidence shards (Hop 0 vs Hop 1+)
                if meta["tier"] == "tier2_dev":
                    raw_by_key[(meta["benchmark"], meta["policy_name"], int(meta["g_agents"]), meta["item_id"])] = raw
                    for raw_m, parsed_m in zip(raw.get("messages", []), msgs):
                        if parsed_m.round_idx == last_r and parsed_m.oracle_has_evidence:
                            for h in raw_m.get("oracle_hop_indices") or []:
                                hop_silence_buckets[(meta["benchmark"], meta["policy_name"], int(h))].append(
                                    parsed_m.silence_status == SilenceStatus.STRICT_SILENT
                                )

                gold = [str(x) for x in meta["answers_gold"]]
                answerable = bool(meta["answerable"])

                # 1. All-G Decentralized Record
                all_g_ans: list[AgentAnswer] = []
                for a in raw.get("all_g_answers", []):
                    ext, fmt_ok = extract_final_answer(str(a.get("raw_text", "")))
                    f1, em, sf1 = _score_answer_item(meta["benchmark"], ext, gold, answerable)
                    all_g_ans.append(
                        AgentAnswer(
                            agent_idx=int(a["agent_idx"]),
                            reader_mode="all_g",
                            raw_text=str(a.get("raw_text", "")),
                            extracted_answer=ext,
                            strict_format_pass=fmt_ok,
                            gen_tokens=int(a.get("gen_tokens", 0)),
                            cached_prefill_tokens=int(a.get("cached_prefill_tokens", 0)),
                            uncached_prefill_tokens=int(a.get("uncached_prefill_tokens", 0)),
                            latency_ms=float(a.get("latency_ms", 0.0)),
                            f1=f1,
                            em=em,
                            set_f1=sf1,
                        )
                    )
                fmt_ans = [a.f1 for a in all_g_ans if a.strict_format_pass]
                rec_all_g = RolloutRecord(
                    run_id=run_id,
                    benchmark=meta["benchmark"],
                    tier=meta["tier"],
                    item_id=meta["item_id"],
                    category=meta["category"],
                    model_id=meta["model_id"],
                    policy_name=meta["policy_name"],
                    g_agents=int(meta["g_agents"]),
                    num_rounds=int(meta["num_rounds"]),
                    reader_mode="all_g",
                    messages=msgs,
                    answers=all_g_ans,
                    round_barrier_ms=[float(x) for x in raw.get("round_barriers_ms", [])],
                    answer_barrier_ms=float(raw.get("all_g_barrier_ms", 0.0)),
                    mean_f1=float(np.mean([a.f1 for a in all_g_ans])) if all_g_ans else 0.0,
                    mean_em=float(np.mean([a.em for a in all_g_ans])) if all_g_ans else 0.0,
                    format_pass_rate=float(np.mean([float(a.strict_format_pass) for a in all_g_ans])) if all_g_ans else 0.0,
                    solved_given_format_f1=float(np.mean(fmt_ans)) if fmt_ans else None,
                    true_silence_rate=conf["true_silence_rate"],
                    false_silence_rate=conf["false_silence_rate"],
                    premature_guess_rate=conf["premature_guess_rate"],
                    board_tokens_total=board.board_tokens,
                    board_signal_density=board.board_signal_density,
                    total_cached_prefill_tokens=sum(m.cached_prefill_tokens for m in msgs)
                    + sum(a.cached_prefill_tokens for a in all_g_ans),
                    total_uncached_prefill_tokens=sum(m.uncached_prefill_tokens for m in msgs)
                    + sum(a.uncached_prefill_tokens for a in all_g_ans),
                    total_decode_tokens=sum(m.gen_tokens for m in msgs) + sum(a.gen_tokens for a in all_g_ans),
                    metadata={
                        "leaky_silence_rate": conf["leaky_silence_rate"],
                        "r2_cached_prefill_tokens": sum(a.cached_prefill_tokens for a in all_g_ans),
                        "r2_uncached_prefill_tokens": sum(a.uncached_prefill_tokens for a in all_g_ans),
                        "any_shard_truncated": bool(meta.get("any_shard_truncated", False)),
                        "board_truncated": bool(meta.get("board_truncated", False)),
                    },
                )
                store.append(rec_all_g)
                all_records.append(rec_all_g)

                # 2. Production 1-Reader Synthesizer Record
                one_raw = raw.get("one_reader_answer") or {}
                ext1, fmt1 = extract_final_answer(str(one_raw.get("raw_text", "")))
                f1_1, em_1, sf1_1 = _score_answer_item(meta["benchmark"], ext1, gold, answerable)
                one_ans = AgentAnswer(
                    agent_idx=0,
                    reader_mode="one_reader",
                    raw_text=str(one_raw.get("raw_text", "")),
                    extracted_answer=ext1,
                    strict_format_pass=fmt1,
                    gen_tokens=int(one_raw.get("gen_tokens", 0)),
                    cached_prefill_tokens=int(one_raw.get("cached_prefill_tokens", 0)),
                    uncached_prefill_tokens=int(one_raw.get("uncached_prefill_tokens", 0)),
                    latency_ms=float(one_raw.get("latency_ms", 0.0)),
                    f1=f1_1,
                    em=em_1,
                    set_f1=sf1_1,
                )
                rec_one = RolloutRecord(
                    run_id=run_id,
                    benchmark=meta["benchmark"],
                    tier=meta["tier"],
                    item_id=meta["item_id"],
                    category=meta["category"],
                    model_id=meta["model_id"],
                    policy_name=meta["policy_name"],
                    g_agents=int(meta["g_agents"]),
                    num_rounds=int(meta["num_rounds"]),
                    reader_mode="one_reader",
                    messages=[],  # already stored under all_g to avoid duplicate message rows
                    answers=[one_ans],
                    round_barrier_ms=[float(x) for x in raw.get("round_barriers_ms", [])],
                    answer_barrier_ms=float(raw.get("one_reader_barrier_ms", 0.0)),
                    mean_f1=f1_1,
                    mean_em=em_1,
                    format_pass_rate=float(fmt1),
                    solved_given_format_f1=f1_1 if fmt1 else None,
                    true_silence_rate=conf["true_silence_rate"],
                    false_silence_rate=conf["false_silence_rate"],
                    premature_guess_rate=conf["premature_guess_rate"],
                    board_tokens_total=board.board_tokens,
                    board_signal_density=board.board_signal_density,
                    total_cached_prefill_tokens=sum(m.cached_prefill_tokens for m in msgs) + one_ans.cached_prefill_tokens,
                    total_uncached_prefill_tokens=sum(m.uncached_prefill_tokens for m in msgs) + one_ans.uncached_prefill_tokens,
                    total_decode_tokens=sum(m.gen_tokens for m in msgs) + one_ans.gen_tokens,
                    metadata={"r2_uncached_prefill_tokens": one_ans.uncached_prefill_tokens},
                )
                store.append(rec_one)
                all_records.append(rec_one)

        # Ingest Gated/Routed 1-Reader Replay baselines (B2, B3a, B3b, A2 TopK)
        if raw_gates_jsonl is not None and raw_gates_jsonl.exists():
            with raw_gates_jsonl.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    g_raw = json.loads(line)
                    meta = g_raw["task_meta"]
                    gs = g_raw["gate_stats"]
                    one_raw = g_raw["one_reader_answer"]
                    ext1, fmt1 = extract_final_answer(str(one_raw.get("raw_text", "")))
                    gold = [str(x) for x in meta["answers_gold"]]
                    f1_1, em_1, sf1_1 = _score_answer_item(meta["benchmark"], ext1, gold, bool(meta["answerable"]))
                    one_ans = AgentAnswer(
                        agent_idx=0,
                        reader_mode="one_reader",
                        raw_text=str(one_raw.get("raw_text", "")),
                        extracted_answer=ext1,
                        strict_format_pass=fmt1,
                        gen_tokens=int(one_raw.get("gen_tokens", 0)),
                        cached_prefill_tokens=int(one_raw.get("cached_prefill_tokens", 0)),
                        uncached_prefill_tokens=int(one_raw.get("uncached_prefill_tokens", 0)),
                        latency_ms=float(one_raw.get("latency_ms", 0.0)),
                        f1=f1_1,
                        em=em_1,
                        set_f1=sf1_1,
                    )
                    rec_gate = RolloutRecord(
                        run_id=run_id,
                        benchmark=meta["benchmark"],
                        tier=meta["tier"],
                        item_id=meta["item_id"],
                        category=meta["category"],
                        model_id=meta["model_id"],
                        policy_name=meta["policy_name"],
                        g_agents=int(meta["g_agents"]),
                        num_rounds=int(meta["num_rounds"]),
                        reader_mode="one_reader",
                        messages=[],
                        answers=[one_ans],
                        round_barrier_ms=[],
                        answer_barrier_ms=float(g_raw.get("one_reader_barrier_ms", 0.0)),
                        mean_f1=f1_1,
                        mean_em=em_1,
                        format_pass_rate=float(fmt1),
                        solved_given_format_f1=f1_1 if fmt1 else None,
                        true_silence_rate=gs.get("true_silence_rate"),
                        false_silence_rate=gs.get("false_silence_rate"),
                        premature_guess_rate=gs.get("premature_guess_rate"),
                        board_tokens_total=int(gs.get("board_tokens", 0)),
                        board_signal_density=float(gs.get("board_signal_density", 0.0)),
                        total_cached_prefill_tokens=one_ans.cached_prefill_tokens,
                        total_uncached_prefill_tokens=one_ans.uncached_prefill_tokens,
                        total_decode_tokens=one_ans.gen_tokens,
                        metadata={"source_policy": meta.get("source_policy", "")},
                    )
                    store.append(rec_gate)
                    all_records.append(rec_gate)

    t2 = [r for r in all_records if r.tier == "tier2_dev"]
    grouped: dict[tuple[str, str, str, int], list[RolloutRecord]] = defaultdict(list)
    for r in t2:
        grouped[(r.benchmark, r.reader_mode, r.policy_name, r.g_agents)].append(r)

    scaling_table: list[dict[str, Any]] = []
    for (bench, rmode, pol, g), recs in sorted(grouped.items()):
        s = summarize_rollouts(recs)
        r2_uncached = [float(r.metadata.get("r2_uncached_prefill_tokens", 0)) for r in recs]
        r2_cached = [float(r.metadata.get("r2_cached_prefill_tokens", 0)) for r in recs]
        leaky = [float(r.metadata.get("leaky_silence_rate", 0.0)) for r in recs if "leaky_silence_rate" in r.metadata]
        scaling_table.append(
            {
                "benchmark": bench,
                "reader_mode": rmode,
                "policy_name": pol,
                "g_agents": g,
                **s,
                "mean_r2_uncached_prefill_tokens": round(float(np.mean(r2_uncached)), 1) if r2_uncached else 0.0,
                "mean_r2_cached_prefill_tokens": round(float(np.mean(r2_cached)), 1) if r2_cached else 0.0,
                "mean_leaky_silence_rate": round(float(np.mean(leaky)), 4) if leaky else None,
            }
        )

    paired_tests: dict[str, Any] = {}
    for bench in ("musique", "longmemeval_s", "graphwalks"):
        for rmode in ("all_g", "one_reader"):
            b0_map = {
                (r.item_id, r.g_agents): r
                for r in t2
                if r.benchmark == bench and r.reader_mode == rmode and r.policy_name == VANILLA_BROADCAST.name
            }
            for cand_pol in sorted({r.policy_name for r in t2 if r.benchmark == bench and r.reader_mode == rmode and r.policy_name != VANILLA_BROADCAST.name}):
                cand_map = {
                    (r.item_id, r.g_agents): r
                    for r in t2
                    if r.benchmark == bench and r.reader_mode == rmode and r.policy_name == cand_pol
                }
                common_keys = sorted(set(b0_map) & set(cand_map))
                if len(common_keys) >= 5:
                    f1_comp = paired_bootstrap_ci(
                        [b0_map[k].mean_f1 for k in common_keys],
                        [cand_map[k].mean_f1 for k in common_keys],
                        n_resamples=5000,
                    )
                    paired_tests[f"{bench}__{rmode}__{cand_pol}_vs_B0"] = f1_comp.to_dict()

    hop_fsr = {
        f"{b}__{pol}__hop{h}": {
            "n_shards": len(flags),
            "false_silence_rate": round(float(np.mean(flags)), 4),
        }
        for (b, pol, h), flags in sorted(hop_silence_buckets.items())
    }

    b0_allg = [r for r in t2 if r.reader_mode == "all_g" and r.policy_name == VANILLA_BROADCAST.name]
    b1_allg = [r for r in t2 if r.reader_mode == "all_g" and r.policy_name == PROMPT_SILENCE.name]
    kill_bar = {"evaluated": False}
    if b0_allg and b1_allg:
        b0_r2_tok = float(np.mean([r.board_tokens_total for r in b0_allg]))
        b1_r2_tok = float(np.mean([r.board_tokens_total for r in b1_allg]))
        board_reduction = 1.0 - (b1_r2_tok / max(b0_r2_tok, 1.0))
        b0_f1 = float(np.mean([r.mean_f1 for r in b0_allg]))
        b1_f1 = float(np.mean([r.mean_f1 for r in b1_allg]))
        f1_delta = b1_f1 - b0_f1
        b1_fsr_vals = [r.false_silence_rate for r in b1_allg if r.false_silence_rate is not None]
        b1_fsr = float(np.mean(b1_fsr_vals)) if b1_fsr_vals else 1.0
        prompt_sufficient = (board_reduction >= 0.85) and (f1_delta >= -0.01) and (b1_fsr <= 0.03)
        kill_bar = {
            "evaluated": True,
            "b0_mean_board_tokens": round(b0_r2_tok, 1),
            "b1_mean_board_tokens": round(b1_r2_tok, 1),
            "board_token_reduction_frac": round(board_reduction, 4),
            "b0_mean_f1": round(b0_f1, 4),
            "b1_mean_f1": round(b1_f1, 4),
            "f1_delta_b1_minus_b0": round(f1_delta, 4),
            "b1_mean_false_silence_rate": round(b1_fsr, 4),
            "prompt_sufficiency_kill_bar_triggered": prompt_sufficient,
            "verdict": (
                "PROMPT_SUFFICIENT_NO_RL_NEEDED"
                if prompt_sufficient
                else "REAL_PARETO_GAP_EXPOSED_PROCEED_TO_STAGE2"
            ),
        }

    summary = {
        "run_id": run_id,
        "db_path": str(db_path),
        "jsonl_path": str(jsonl_path),
        "n_rollout_records": len(all_records),
        "kill_bar_check": kill_bar,
        "hop_stratified_false_silence": hop_fsr,
        "scaling_table": scaling_table,
        "paired_bootstrap_vs_b0": paired_tests,
    }
    (art_dir / f"{run_id}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build stratified 20+ verbatim raw transcript audit pack
    _write_raw_transcript_audit_pack(art_dir / f"{run_id}_raw_transcript_audit_pack.md", t2, raw_by_key)
    _plot_mve0_scaling_pareto(art_dir / "plots" / f"{run_id}_scaling_pareto.png", scaling_table)
    return summary


def _write_raw_transcript_audit_pack(
    out_md: Path,
    t2_records: list[RolloutRecord],
    raw_by_key: dict[tuple[str, str, int, str], dict[str, Any]],
) -> None:
    """Write >= 20 stratified verbatim raw transcripts covering wins, false silence, leaks, and chatter."""
    lines = [
        "# Baseline Silence Evaluation Transcript Pack",
        "",
        "> Unedited model outputs extracted directly from `mve0` raw traces (zero cherry-picking).",
        "",
    ]
    all_g_t2 = [r for r in t2_records if r.reader_mode == "all_g"]

    buckets: list[tuple[str, list[RolloutRecord]]] = [
        (
            "1. Cooperative Paralysis / High False Silence (B1 Prompt-Silence dropped evidence!)",
            sorted(
                [r for r in all_g_t2 if r.policy_name == PROMPT_SILENCE.name and (r.false_silence_rate or 0.0) > 0.0],
                key=lambda x: -(x.false_silence_rate or 0.0),
            )[:6],
        ),
        (
            "2. Leaky Silence & Format Failures (emitted `<SILENT/>` + chatter or bad `<ANSWER>` tags)",
            sorted(
                [r for r in all_g_t2 if (r.metadata.get("leaky_silence_rate") or 0.0) > 0.0 or r.format_pass_rate < 0.8],
                key=lambda x: (x.format_pass_rate, -(x.metadata.get("leaky_silence_rate") or 0.0)),
            )[:5],
        ),
        (
            "3. High-G Chatter Wall (B0 Vanilla Broadcast at G=32/64)",
            sorted(
                [r for r in all_g_t2 if r.policy_name == VANILLA_BROADCAST.name and r.g_agents >= 32],
                key=lambda x: -x.board_tokens_total,
            )[:5],
        ),
        (
            "4. Clean Silence Wins (High TSR + Low FSR + High F1)",
            sorted(
                [
                    r
                    for r in all_g_t2
                    if r.policy_name in {PROMPT_SILENCE.name, TWO_PHASE_SPARSE_HEADER.name}
                    and r.mean_f1 >= 0.7
                    and (r.true_silence_rate or 0.0) >= 0.7
                ],
                key=lambda x: (-x.mean_f1, -(x.true_silence_rate or 0.0)),
            )[:6],
        ),
    ]

    for title, recs in buckets:
        lines.append(f"## {title}")
        lines.append("")
        if not recs:
            lines.append("*(No items matched this failure/win bucket.)*")
            lines.append("")
            continue
        for idx, r in enumerate(recs, 1):
            raw = raw_by_key.get((r.benchmark, r.policy_name, r.g_agents, r.item_id), {})
            q_txt = raw.get("question", "")[:240]
            gold = (raw.get("task_meta") or {}).get("answers_gold", [])
            lines.append(
                f"### [{idx}] `{r.benchmark}` | `{r.item_id}` (`{r.category}`) | `{r.policy_name}` | `G={r.g_agents}`"
            )
            lines.append(
                f"- **Scores:** `F1={r.mean_f1:.3f}`, `EM={r.mean_em:.3f}`, `FmtPass={r.format_pass_rate:.2f}`, "
                f"`TSR={r.true_silence_rate}`, `FSR={r.false_silence_rate}`, `BoardTok={r.board_tokens_total}`, "
                f"`Barrier={sum(r.round_barrier_ms) + r.answer_barrier_ms:.1f}ms`"
            )
            lines.append(f"- **Question:** {q_txt}")
            lines.append(f"- **Gold:** `{gold}`")
            # Show up to 2 evidence-shard emissions and 2 non-evidence emissions verbatim
            ev_ms = [m for m in r.messages if m.oracle_has_evidence][:2]
            non_ms = [m for m in r.messages if not m.oracle_has_evidence][:2]
            for m in ev_ms:
                lines.append(
                    f"  - **Evidence Agent {m.agent_idx} (r={m.round_idx}, {m.silence_status.value}, p0_sil={m.silent_prob_step0}):** "
                    f"`{m.raw_text[:260].replace(chr(10), ' ')}`"
                )
            for m in non_ms:
                lines.append(
                    f"  - **Distractor Agent {m.agent_idx} (r={m.round_idx}, {m.silence_status.value}, p0_sil={m.silent_prob_step0}):** "
                    f"`{m.raw_text[:260].replace(chr(10), ' ')}`"
                )
            if r.answers:
                a0 = r.answers[0]
                lines.append(f"  - **Sample Answer (Agent 0):** `{a0.raw_text[:220].replace(chr(10), ' ')}` -> extracted=`{a0.extracted_answer}`")
            lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def _plot_mve0_scaling_pareto(out_png: Path, scaling_table: list[dict[str, Any]]) -> None:
    """Plot 3-panel baseline scaling figure: F1, board prefill tokens, and p95 barrier latency."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    rows = [r for r in scaling_table if r["reader_mode"] == "all_g"]
    if not rows:
        rows = scaling_table
    if not rows:
        return

    benchmarks = sorted({r["benchmark"] for r in rows})
    policies = sorted({r["policy_name"] for r in rows})
    fig, axes = plt.subplots(len(benchmarks), 3, figsize=(15, 4.2 * len(benchmarks)), squeeze=False)
    colors = {"B0_vanilla_broadcast": "#d62728", "B1_prompt_silence": "#1f77b4", "A_two_phase_header": "#2ca02c"}

    for bi, bench in enumerate(benchmarks):
        b_rows = [r for r in rows if r["benchmark"] == bench]
        for pol in policies:
            p_rows = sorted([r for r in b_rows if r["policy_name"] == pol], key=lambda x: x["g_agents"])
            if not p_rows:
                continue
            gs = [r["g_agents"] for r in p_rows]
            f1s = [r["mean_f1"] for r in p_rows]
            btoks = [r["mean_board_tokens"] for r in p_rows]
            p95s = [r["p95_barrier_ms"] for r in p_rows]
            col = colors.get(pol, "#7f7f7f")

            axes[bi][0].plot(gs, f1s, marker="o", linewidth=2, label=pol, color=col)
            axes[bi][1].plot(gs, btoks, marker="s", linewidth=2, label=pol, color=col)
            axes[bi][2].plot(gs, p95s, marker="^", linewidth=2, label=pol, color=col)

        axes[bi][0].set_title(f"{bench}: All-G Answer F1 vs G")
        axes[bi][0].set_xlabel("Swarm Size (G agents)")
        axes[bi][0].set_ylabel("Mean F1")
        axes[bi][0].grid(True, alpha=0.3)
        axes[bi][0].legend(fontsize=8)

        axes[bi][1].set_title(f"{bench}: Shared Board Tokens |B| vs G")
        axes[bi][1].set_xlabel("Swarm Size (G agents)")
        axes[bi][1].set_ylabel("Mean Board Tokens")
        axes[bi][1].grid(True, alpha=0.3)

        axes[bi][2].set_title(f"{bench}: p95 End-to-End Barrier Latency (ms)")
        axes[bi][2].set_xlabel("Swarm Size (G agents)")
        axes[bi][2].set_ylabel("p95 Barrier Latency (ms)")
        axes[bi][2].grid(True, alpha=0.3)

    fig.suptitle("Baseline Silence Evaluation (Qwen2.5-7B-Instruct on H100 vLLM APC)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
