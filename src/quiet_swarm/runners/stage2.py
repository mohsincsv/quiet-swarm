"""Post-training payload builder, dev-split evaluation analyzer, plots, and transcript pack."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from quiet_swarm.baselines.prompts import (
    BALANCED_SILENCE,
    PROMPT_SILENCE,
    TWO_PHASE_SPARSE_HEADER,
    VANILLA_BROADCAST,
    PolicyPromptSpec,
)
from quiet_swarm.benchmarks.graphwalks import load_graphwalks
from quiet_swarm.benchmarks.longmemeval import load_longmemeval_s
from quiet_swarm.benchmarks.musique import load_musique_split
from quiet_swarm.benchmarks.sharding import shard_benchmark_item
from quiet_swarm.cost_model import estimate_eval_workload, summarize_stage_budget
from quiet_swarm.protocol import (
    build_board,
    extract_final_answer,
)
from quiet_swarm.runners.mve0 import (
    _build_musique_distractor_pool,
    _make_task_dict,
    _parse_raw_messages,
    _score_answer_item,
    _stratified_select,
)
from quiet_swarm.schemas import AgentAnswer, RolloutRecord
from quiet_swarm.telemetry.metrics import compute_silence_confusion, summarize_rollouts
from quiet_swarm.telemetry.stats import paired_bootstrap_ci
from quiet_swarm.telemetry.trace_store import TraceStore

TRAINED_METHODS = (
    "D_sft_distill",
    "B1_rl_como_loo",
    "B2_rl_flat_tax",
    "C_rl_aodr",
    "C2_rl_aodr_v2",
)

ALL_STAGE2_POLICIES = (
    VANILLA_BROADCAST.name,
    PROMPT_SILENCE.name,
    BALANCED_SILENCE.name,
    TWO_PHASE_SPARSE_HEADER.name,
    *TRAINED_METHODS,
)


def _policy_spec_for(policy_name: str) -> PolicyPromptSpec:
    if policy_name == VANILLA_BROADCAST.name:
        return VANILLA_BROADCAST
    if policy_name == PROMPT_SILENCE.name:
        return PROMPT_SILENCE
    if policy_name == BALANCED_SILENCE.name:
        return BALANCED_SILENCE
    if policy_name == TWO_PHASE_SPARSE_HEADER.name:
        return TWO_PHASE_SPARSE_HEADER
    # All 4 trained policies share the exact same BALANCED_SILENCE prompt template (tested untrained as B1b!)
    return PolicyPromptSpec(
        name=policy_name,
        system_prompt=BALANCED_SILENCE.system_prompt,
        round1_directive=BALANCED_SILENCE.round1_directive,
        followup_round_directive=BALANCED_SILENCE.followup_round_directive,
        max_msg_tokens=BALANCED_SILENCE.max_msg_tokens,
        allow_silence=True,
        cluster=policy_name,
    )


def build_stage2_payloads(repo_root: Path) -> dict[str, Any]:
    """Build leak-free training queries, dev evaluation suite, and cost manifest."""
    raw = repo_root / "data" / "raw_cache"
    out_dir = repo_root / "artifacts" / "stage2_payloads"
    out_dir.mkdir(parents=True, exist_ok=True)

    mus_fit_all = load_musique_split(
        raw / "bdsaglam__musique" / "musique_ans_v1.0_train.jsonl",
        source_split="train",
        tier_filter="tier1_fit",
        max_items=None,
    )
    gw_fit_all = load_graphwalks(
        raw / "openai__graphwalks" / "graphwalks_128k_and_shorter.parquet",
        tier_filter="tier1_fit",
    )
    gw_fit_compact = [x for x in gw_fit_all if int(x.metadata.get("prompt_chars", 0)) <= 24000]

    mus_train_sel = _stratified_select(mus_fit_all, 140, salt="stage2_t1_train")
    gw_train_sel = _stratified_select(gw_fit_compact, 100, salt="stage2_t1_train")
    mus_fit_pool = _build_musique_distractor_pool(mus_fit_all[:500])

    # Interleave 2 MuSiQue + 2 GraphWalks per 4-query step
    train_items_interleaved = []
    mi = gi = 0
    while mi < len(mus_train_sel) or gi < len(gw_train_sel):
        for _ in range(2):
            if mi < len(mus_train_sel):
                train_items_interleaved.append(mus_train_sel[mi])
                mi += 1
        for _ in range(2):
            if gi < len(gw_train_sel):
                train_items_interleaved.append(gw_train_sel[gi])
                gi += 1

    train_records: list[dict[str, Any]] = []
    for it in train_items_interleaved:
        assert it.tier == "tier1_fit", f"Non-training split leakage: {it.tier}"
        assert it.benchmark in {"musique", "graphwalks"}, f"OOD leakage in training: {it.benchmark}"
        shards = shard_benchmark_item(
            it,
            g_agents=8,
            distractor_pool=(mus_fit_pool if it.benchmark == "musique" else None),
        )
        train_records.append(
            {
                "benchmark": it.benchmark,
                "tier": it.tier,
                "item_id": it.item_id,
                "category": it.category,
                "question": it.question,
                "answers": it.answers,
                "answerable": True,
                "system_prompt": BALANCED_SILENCE.system_prompt,
                "round1_directive": BALANCED_SILENCE.round1_directive,
                "shards": [
                    {
                        "shard_idx": s.shard_idx,
                        "text": s.text,
                        "oracle_has_evidence": s.oracle_has_evidence,
                        "oracle_hop_indices": s.oracle_hop_indices,
                    }
                    for s in shards
                ],
            }
        )

    train_path = out_dir / "stage2_train_tier1.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for r in train_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    mus_dev = load_musique_split(
        raw / "bdsaglam__musique" / "musique_full_v1.0_dev.jsonl",
        source_split="dev",
        tier_filter="tier2_dev",
    )
    gw_dev = load_graphwalks(
        raw / "openai__graphwalks" / "graphwalks_128k_and_shorter.parquet",
        tier_filter="tier2_dev",
    )
    lme_dev = load_longmemeval_s(
        raw / "xiaowu0162__longmemeval-cleaned" / "longmemeval_s_cleaned.json",
        tier_filter="tier2_dev",
    )

    mus_dev_pool = _build_musique_distractor_pool(mus_dev[:500])
    mus_ans_sel = _stratified_select([x for x in mus_dev if x.answerable], 16, salt="stage2_t2_ans")
    mus_abs_sel = _stratified_select([x for x in mus_dev if x.answerable], 5, salt="stage2_t2_abs") + _stratified_select(
        [x for x in mus_dev if not x.answerable], 5, salt="stage2_t2_abs"
    )
    gw_dev_sel = _stratified_select(gw_dev, 12, salt="stage2_t2_gw")
    lme_dev_sel = _stratified_select(lme_dev, 10, salt="stage2_t2_lme")

    eval_tasks: list[dict[str, Any]] = []
    for pol_name in ALL_STAGE2_POLICIES:
        spec = _policy_spec_for(pol_name)

        # (a) Clean MuSiQue-Ans (NO <UNANSWERABLE/> escape hatch!) across G in {4, 8, 16, 32, 64}
        for g in (4, 8, 16, 32, 64):
            n_rounds = 2 if pol_name == TWO_PHASE_SPARSE_HEADER.name else 1
            for it in mus_ans_sel:
                t = _make_task_dict(
                    it,
                    spec,
                    g_agents=g,
                    num_rounds=n_rounds,
                    allow_unanswerable_prompt=False,
                    distractor_pool=mus_dev_pool,
                )
                t["benchmark"] = "musique_ans"
                t["task_id"] = t["task_id"].replace("__musique__", "__musique_ans__")
                eval_tasks.append(t)

        # (b) Dedicated Balanced MuSiQue-Abstention slice (6 ans + 6 unans, G=16)
        for it in mus_abs_sel:
            t = _make_task_dict(
                it,
                spec,
                g_agents=16,
                num_rounds=1,
                allow_unanswerable_prompt=True,
                distractor_pool=mus_dev_pool,
            )
            t["benchmark"] = "musique_abstention"
            t["task_id"] = t["task_id"].replace("__musique__", "__musique_abstention__")
            eval_tasks.append(t)

        # (c) Multi-Round GraphWalks (T=2, G in {4, 16, 32})
        for g in (4, 16, 32):
            for it in gw_dev_sel:
                eval_tasks.append(
                    _make_task_dict(it, spec, g_agents=g, num_rounds=2, allow_unanswerable_prompt=False)
                )

        # (d) 100% Out-of-Domain Zero-Shot LongMemEval-S (G in {8, 16, 32, 64})
        for g in (8, 16, 32, 64):
            for it in lme_dev_sel:
                eval_tasks.append(
                    _make_task_dict(it, spec, g_agents=g, num_rounds=1, allow_unanswerable_prompt=False)
                )

    eval_path = out_dir / "stage2_eval_tier2.jsonl"
    with eval_path.open("w", encoding="utf-8") as fh:
        for t in eval_tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    n_pol = len(ALL_STAGE2_POLICIES)
    eval_workloads = [
        *[
            estimate_eval_workload(
                label=f"S2_eval_musique_ans_16q_G{g}_{n_pol}pol",
                gpu_type="H100",
                n_queries=16,
                g_agents=g,
                n_policies=n_pol,
                num_rounds=1,
                avg_doc_tokens=2586.7 * max(1.0, g / 20.0),
                expected_active_frac=0.35,
                reader_mode="both",
                overhead_multiplier=0.80,
            )
            for g in (4, 8, 16, 32, 64)
        ],
        estimate_eval_workload(
            label=f"S2_eval_musique_abs_10q_G16_{n_pol}pol",
            gpu_type="H100",
            n_queries=10,
            g_agents=16,
            n_policies=n_pol,
            num_rounds=1,
            avg_doc_tokens=2586.7,
            expected_active_frac=0.35,
            reader_mode="both",
            overhead_multiplier=0.80,
        ),
        *[
            estimate_eval_workload(
                label=f"S2_eval_graphwalks_12q_T2_G{g}_{n_pol}pol",
                gpu_type="H100",
                n_queries=12,
                g_agents=g,
                n_policies=n_pol,
                num_rounds=2,
                avg_doc_tokens=14799.9,
                expected_active_frac=0.35,
                reader_mode="both",
                overhead_multiplier=0.80,
            )
            for g in (4, 16, 32)
        ],
        *[
            estimate_eval_workload(
                label=f"S2_eval_longmemeval_zeroshot_10q_G{g}_{n_pol}pol",
                gpu_type="H100",
                n_queries=10,
                g_agents=g,
                n_policies=n_pol,
                num_rounds=1,
                avg_doc_tokens=124406.2,
                expected_active_frac=0.30,
                reader_mode="both",
                overhead_multiplier=0.80,
            )
            for g in (8, 16, 32, 64)
        ],
    ]
    eval_budget = summarize_stage_budget(eval_workloads, gpu_type="H100", num_container_starts=1, hard_cap_usd=27.73)

    cost_proposal = {
        "modal_profile": os.environ.get("MODAL_PROFILE", "default"),
        "credits_total_usd": 30.0,
        "spent_stage1_mve0_usd": 2.271,
        "remaining_credits_usd": 27.729,
        "option_a_full_60step_recommended": {
            "train_smoke_2step_preflight": {"runtime_min": 3.3, "est_usd": 0.25},
            "train_5_methods_48steps": {
                "methods": list(TRAINED_METHODS),
                "runtime_min": 46.9,
                "est_usd": 3.51,
            },
            "eval_9_policies_multilora_tier2_dev": {
                "n_eval_tasks": len(eval_tasks),
                "runtime_min": eval_budget["total_runtime_minutes"],
                "est_usd": eval_budget["total_est_usd"],
            },
            "stage2_total_runtime_min": round(50.2 + float(eval_budget["total_runtime_minutes"]), 1),
            "stage2_total_est_usd": round(3.76 + float(eval_budget["total_est_usd"]), 2),
            "hard_watchdog_cap_usd": 8.64,
            "projected_cumulative_after_stage2_usd": round(2.271 + 3.76 + float(eval_budget["total_est_usd"]), 2),
            "remaining_for_stage3_cross_model_usd": round(27.729 - (3.76 + float(eval_budget["total_est_usd"])), 2),
        },
        "eval_budget_breakdown": eval_budget,
    }

    (repo_root / "artifacts" / "stage2_modal_cost_proposal.json").write_text(
        json.dumps(cost_proposal, indent=2), encoding="utf-8"
    )
    meta = {
        "train_path": str(train_path),
        "n_train_queries": len(train_records),
        "eval_path": str(eval_path),
        "n_eval_tasks": len(eval_tasks),
        "policies": list(ALL_STAGE2_POLICIES),
        "cost_proposal_path": str(repo_root / "artifacts" / "stage2_modal_cost_proposal.json"),
    }
    (out_dir / "stage2_payload_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _plot_training_dynamics(adapters_dir: Path, out_png: Path) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves: dict[str, list[dict[str, Any]]] = {}
    for m in TRAINED_METHODS:
        p = adapters_dir / m / "train_curve.jsonl"
        if p.exists():
            curves[m] = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not curves:
        return False

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    colors = {
        "D_sft_distill": "#9467bd",
        "B1_rl_como_loo": "#ff7f0e",
        "B2_rl_flat_tax": "#d62728",
        "C_rl_aodr": "#8c564b",
        "C2_rl_aodr_v2": "#2ca02c",
    }

    def _smooth(vals: list[float], w: int = 5) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float64)
        if len(arr) < w:
            return arr
        kernel = np.ones(w) / float(w)
        return np.convolve(arr, kernel, mode="valid")

    for m, rows in curves.items():
        steps = [r["step"] for r in rows]
        c = colors.get(m, "#333333")
        s_x = steps[4:] if len(steps) >= 5 else steps
        axes[0][0].plot(s_x, _smooth([r["solved_given_format"] for r in rows]), label=f"{m} (Solved|Fmt)", color=c, lw=2)
        axes[0][0].plot(s_x, _smooth([r["format_pass_rate"] for r in rows]), ls="--", alpha=0.5, color=c, lw=1.2)
        axes[0][1].plot(s_x, _smooth([r["true_silence_rate"] for r in rows]), label=m, color=c, lw=2)
        axes[1][0].plot(s_x, _smooth([r["false_silence_rate"] for r in rows]), label=m, color=c, lw=2)
        axes[1][1].plot(s_x, _smooth([r["mean_board_tokens"] for r in rows]), label=m, color=c, lw=2)

    axes[0][0].set_title("Solved-Given-Format (solid) & Format-Pass (dashed)")
    axes[0][0].set_xlabel("Training Step")
    axes[0][0].set_ylabel("Score / Rate")
    axes[0][0].grid(True, alpha=0.3)
    axes[0][0].legend(fontsize=8)

    axes[0][1].set_title("True Silence Rate (Noise Suppression on Non-Evidence)")
    axes[0][1].set_xlabel("Training Step")
    axes[0][1].set_ylabel("TSR")
    axes[0][1].grid(True, alpha=0.3)
    axes[0][1].legend(fontsize=8)

    axes[1][0].set_title("False Silence Rate (Cooperative Paralysis Detector — Lower is Better)")
    axes[1][0].set_xlabel("Training Step")
    axes[1][0].set_ylabel("FSR")
    axes[1][0].grid(True, alpha=0.3)
    axes[1][0].legend(fontsize=8)

    axes[1][1].set_title("Mean Shared Board Tokens |B| During Training")
    axes[1][1].set_xlabel("Training Step")
    axes[1][1].set_ylabel("Board Tokens")
    axes[1][1].grid(True, alpha=0.3)
    axes[1][1].legend(fontsize=8)

    fig.suptitle("Post-Training Dynamics (Qwen2.5-7B-Instruct, Matched LoRA Init)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def _plot_stage2_pareto_scaling(table: list[dict[str, Any]], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    benches = [b for b in ("musique_ans", "graphwalks", "longmemeval_s") if any(r["benchmark"] == b for r in table)]
    if not benches:
        return

    fig, axes = plt.subplots(len(benches), 3, figsize=(16, 4.3 * len(benches)), squeeze=False)
    colors = {
        "B0_vanilla_broadcast": "#7f7f7f",
        "B1_prompt_silence": "#1f77b4",
        "B1b_balanced_silence": "#17becf",
        "A_two_phase_header": "#bcbd22",
        "D_sft_distill": "#9467bd",
        "B1_rl_como_loo": "#ff7f0e",
        "B2_rl_flat_tax": "#d62728",
        "C_rl_aodr": "#8c564b",
        "C2_rl_aodr_v2": "#2ca02c",
    }

    all_g_rows = [r for r in table if r["reader_mode"] == "all_g"]
    for bi, bench in enumerate(benches):
        b_rows = [r for r in all_g_rows if r["benchmark"] == bench]
        pols = [p for p in ALL_STAGE2_POLICIES if any(r["policy_name"] == p for r in b_rows)]
        for pol in pols:
            pr = sorted([r for r in b_rows if r["policy_name"] == pol], key=lambda x: x["g_agents"])
            gs = [r["g_agents"] for r in pr]
            f1s = [r["mean_f1"] for r in pr]
            btoks = [r["mean_board_tokens"] for r in pr]
            col = colors.get(pol, "#333333")
            lw = 2.6 if pol == "C2_rl_aodr_v2" else (1.9 if pol == "C_rl_aodr" else 1.4)
            axes[bi][0].plot(gs, f1s, marker="o", lw=lw, label=pol, color=col)
            axes[bi][1].plot(gs, btoks, marker="s", lw=lw, label=pol, color=col)
            # Panel 3: Pareto scatter at max G (Board Tokens vs F1)
            max_r = pr[-1]
            axes[bi][2].scatter([max_r["mean_board_tokens"]], [max_r["mean_f1"]], s=95 if pol == "C2_rl_aodr_v2" else 55, color=col, label=pol)
            short_lbl = "C2v2" if pol == "C2_rl_aodr_v2" else pol.split("_")[0]
            axes[bi][2].annotate(short_lbl, (max_r["mean_board_tokens"], max_r["mean_f1"]), fontsize=7, xytext=(4, 3), textcoords="offset points")

        tag = " (100% OOD Zero-Shot!)" if bench == "longmemeval_s" else ""
        axes[bi][0].set_title(f"{bench}{tag}: All-G F1 vs G")
        axes[bi][0].set_xlabel("Swarm Size G")
        axes[bi][0].set_ylabel("Mean F1")
        axes[bi][0].grid(True, alpha=0.3)
        axes[bi][0].legend(fontsize=7, ncol=2)

        axes[bi][1].set_title(f"{bench}: Shared Board Tokens |B| vs G")
        axes[bi][1].set_xlabel("Swarm Size G")
        axes[bi][1].set_ylabel("Board Tokens")
        axes[bi][1].grid(True, alpha=0.3)

        axes[bi][2].set_title(f"{bench}: Pareto at Max G (Top-Left = Best)")
        axes[bi][2].set_xlabel("Mean Board Tokens (Lower = Cheaper)")
        axes[bi][2].set_ylabel("Mean F1 (Higher = Better)")
        axes[bi][2].grid(True, alpha=0.3)

    fig.suptitle("Dev-Split Evaluation (Qwen2.5-7B-Instruct on H100 vLLM APC): In-Domain & Unseen Scaling", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _write_stage2_audit_pack(
    out_md: Path,
    records: list[RolloutRecord],
    raw_by_key: dict[tuple[str, str, int, str], dict[str, Any]],
) -> None:
    lines = [
        "# Side-by-Side Raw Transcript Pack",
        "",
        "> Unedited side-by-side comparisons on held-out dev queries across trained and baseline policies.",
        "",
    ]
    all_g = [r for r in records if r.reader_mode == "all_g"]
    compare_pols = ("B1b_balanced_silence", "D_sft_distill", "B1_rl_como_loo", "B2_rl_flat_tax", "C_rl_aodr", "C2_rl_aodr_v2")
    focal_pol = "C2_rl_aodr_v2" if any(r.policy_name == "C2_rl_aodr_v2" for r in all_g) else "C_rl_aodr"

    idx_map: dict[tuple[str, int, str], dict[str, RolloutRecord]] = defaultdict(dict)
    for r in all_g:
        idx_map[(r.benchmark, r.g_agents, r.item_id)][r.policy_name] = r

    # Pick stratified items across musique_ans (G=16, 64), graphwalks (G=16), and OOD zero-shot longmemeval_s (G=32, 64)
    chosen: list[tuple[str, int, str]] = []
    for bench, target_g, count in (
        ("musique_ans", 16, 4),
        ("musique_ans", 64, 4),
        ("graphwalks", 16, 4),
        ("longmemeval_s", 32, 4),
        ("longmemeval_s", 64, 4),
    ):
        cands = [k for k, pmap in sorted(idx_map.items()) if k[0] == bench and k[1] == target_g and focal_pol in pmap]
        # Sort to show both wins and losses of focal policy vs B1b honestly (top 2 deltas + bottom 2 deltas)
        cands.sort(
            key=lambda k: (
                idx_map[k][focal_pol].mean_f1 - idx_map[k].get("B1b_balanced_silence", idx_map[k][focal_pol]).mean_f1
            ),
            reverse=True,
        )
        picks = cands[: count // 2] + cands[-(count - count // 2) :] if len(cands) >= count else cands
        chosen.extend(picks)

    for i, (bench, g, item_id) in enumerate(chosen, 1):
        pmap = idx_map[(bench, g, item_id)]
        any_raw = raw_by_key.get((bench, focal_pol, g, item_id), {})
        q_txt = str(any_raw.get("question", ""))[:220]
        gold = (any_raw.get("task_meta") or {}).get("answers_gold", [])
        lines.append(f"## [{i}] `{bench}` | `{item_id}` | `G={g}`")
        lines.append(f"- **Question:** {q_txt}")
        lines.append(f"- **Gold:** `{gold}`")
        for pol in compare_pols:
            r = pmap.get(pol)
            if not r:
                continue
            lines.append(
                f"  - **`{pol}`:** `F1={r.mean_f1:.3f}`, `TSR={r.true_silence_rate}`, `FSR={r.false_silence_rate}`, "
                f"`BoardTok={r.board_tokens_total}`, `Barrier={sum(r.round_barrier_ms) + r.answer_barrier_ms:.0f}ms`"
            )
            ev_m = [m for m in r.messages if m.oracle_has_evidence][:1]
            if ev_m:
                lines.append(f"    - Ev Agent {ev_m[0].agent_idx} ({ev_m[0].silence_status.value}): `{ev_m[0].raw_text[:200].replace(chr(10), ' ')}`")
            if r.answers:
                lines.append(f"    - Ans[0]: `{r.answers[0].extracted_answer[:140].replace(chr(10), ' ')}`")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def analyze_stage2_results(
    repo_root: Path,
    raw_eval_jsonl: Path,
    *,
    run_id: str = "stage2_qwen25_7b",
    model_slug: str = "qwen25_7b",
) -> dict[str, Any]:
    """Ingest multi-LoRA dev evaluation results, render plots, and compute paired statistics."""
    art_dir = repo_root / "artifacts"
    db_path = art_dir / f"{run_id}.sqlite"
    jsonl_path = art_dir / f"{run_id}.jsonl"
    if db_path.exists():
        db_path.unlink()
    if jsonl_path.exists():
        jsonl_path.unlink()

    all_records: list[RolloutRecord] = []
    raw_by_key: dict[tuple[str, str, int, str], dict[str, Any]] = {}

    with raw_eval_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            raw = json.loads(line)
            meta = raw["task_meta"]
            msgs = _parse_raw_messages(raw)
            last_r = max((m.round_idx for m in msgs), default=0)
            last_msgs = [m for m in msgs if m.round_idx == last_r]
            board = build_board(last_msgs, round_idx=last_r)
            conf = compute_silence_confusion(last_msgs)
            gold = [str(x) for x in meta["answers_gold"]]
            ans_flag = bool(meta["answerable"])
            raw_by_key[(meta["benchmark"], meta["policy_name"], int(meta["g_agents"]), meta["item_id"])] = raw

            all_g_ans: list[AgentAnswer] = []
            for a in raw.get("all_g_answers", []):
                ext, fmt_ok = extract_final_answer(str(a.get("raw_text", "")))
                f1, em, sf1 = _score_answer_item(meta["benchmark"], ext, gold, ans_flag)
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
                        latency_ms=0.0,
                        f1=f1,
                        em=em,
                        set_f1=sf1,
                    )
                )
            fmt_f1s = [a.f1 for a in all_g_ans if a.strict_format_pass]
            all_records.append(
                RolloutRecord(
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
                    solved_given_format_f1=float(np.mean(fmt_f1s)) if fmt_f1s else None,
                    true_silence_rate=conf["true_silence_rate"],
                    false_silence_rate=conf["false_silence_rate"],
                    premature_guess_rate=conf["premature_guess_rate"],
                    board_tokens_total=board.board_tokens,
                    board_signal_density=board.board_signal_density,
                    total_cached_prefill_tokens=sum(m.cached_prefill_tokens for m in msgs) + sum(a.cached_prefill_tokens for a in all_g_ans),
                    total_uncached_prefill_tokens=sum(m.uncached_prefill_tokens for m in msgs) + sum(a.uncached_prefill_tokens for a in all_g_ans),
                    total_decode_tokens=sum(m.gen_tokens for m in msgs) + sum(a.gen_tokens for a in all_g_ans),
                    metadata={"leaky_silence_rate": conf["leaky_silence_rate"], "r2_uncached_prefill_tokens": sum(a.uncached_prefill_tokens for a in all_g_ans)},
                )
            )

            one_raw = raw.get("one_reader_answer") or {}
            ext1, fmt1 = extract_final_answer(str(one_raw.get("raw_text", "")))
            f1_1, em_1, sf1_1 = _score_answer_item(meta["benchmark"], ext1, gold, ans_flag)
            one_ans = AgentAnswer(
                agent_idx=0,
                reader_mode="one_reader",
                raw_text=str(one_raw.get("raw_text", "")),
                extracted_answer=ext1,
                strict_format_pass=fmt1,
                gen_tokens=int(one_raw.get("gen_tokens", 0)),
                cached_prefill_tokens=int(one_raw.get("cached_prefill_tokens", 0)),
                uncached_prefill_tokens=int(one_raw.get("uncached_prefill_tokens", 0)),
                latency_ms=0.0,
                f1=f1_1,
                em=em_1,
                set_f1=sf1_1,
            )
            all_records.append(
                RolloutRecord(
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
            )

    with TraceStore(db_path, jsonl_path) as store:
        store.append_many(all_records)

    grouped: dict[tuple[str, str, str, int], list[RolloutRecord]] = defaultdict(list)
    for r in all_records:
        grouped[(r.benchmark, r.reader_mode, r.policy_name, r.g_agents)].append(r)

    table = [
        {"benchmark": b, "reader_mode": rm, "policy_name": pol, "g_agents": g, **summarize_rollouts(recs)}
        for (b, rm, pol, g), recs in sorted(grouped.items())
    ]

    # Paired bootstrap of BOTH C2_rl_aodr_v2 and C_rl_aodr against ALL competing clusters/baselines
    paired: dict[str, Any] = {}
    for bench in sorted({r.benchmark for r in all_records}):
        for rm in ("all_g", "one_reader"):
            for cand_pol in ("C2_rl_aodr_v2", "C_rl_aodr"):
                cand_map = {(r.item_id, r.g_agents): r for r in all_records if r.benchmark == bench and r.reader_mode == rm and r.policy_name == cand_pol}
                if not cand_map:
                    continue
                for base_pol in (
                    VANILLA_BROADCAST.name,
                    PROMPT_SILENCE.name,
                    BALANCED_SILENCE.name,
                    TWO_PHASE_SPARSE_HEADER.name,
                    "D_sft_distill",
                    "B1_rl_como_loo",
                    "B2_rl_flat_tax",
                    "C_rl_aodr",
                ):
                    if base_pol == cand_pol:
                        continue
                    b_map = {(r.item_id, r.g_agents): r for r in all_records if r.benchmark == bench and r.reader_mode == rm and r.policy_name == base_pol}
                    keys = sorted(set(cand_map) & set(b_map))
                    if len(keys) >= 5:
                        paired[f"{bench}__{rm}__{cand_pol}_vs_{base_pol}"] = paired_bootstrap_ci(
                            [b_map[k].mean_f1 for k in keys],
                            [cand_map[k].mean_f1 for k in keys],
                            n_resamples=5000,
                        ).to_dict()

    out = {"run_id": run_id, "n_records": len(all_records), "scaling_table": table, "paired_bootstrap": paired}
    (art_dir / f"{run_id}_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Build plots & 20-item side-by-side audit pack
    _plot_training_dynamics(art_dir / "stage2_raw" / "adapters" / model_slug, art_dir / "plots" / f"{run_id}_training_dynamics.png")
    _plot_stage2_pareto_scaling(table, art_dir / "plots" / f"{run_id}_pareto_scaling.png")
    _write_stage2_audit_pack(art_dir / f"{run_id}_raw_transcript_audit_pack.md", all_records, raw_by_key)
    return out
