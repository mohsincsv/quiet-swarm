"""Cross-model holdout and zero-shot BABILong (G=16..128) evaluation runner."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from quiet_swarm.baselines.prompts import (
    BALANCED_SILENCE,
    EXTRACTIVE_COMO_BABILONG,
    VANILLA_BROADCAST,
    PolicyPromptSpec,
)
from quiet_swarm.benchmarks.babilong import load_babilong_file
from quiet_swarm.benchmarks.graphwalks import load_graphwalks
from quiet_swarm.benchmarks.longmemeval import load_longmemeval_s
from quiet_swarm.benchmarks.musique import load_musique_split
from quiet_swarm.cost_model import estimate_eval_workload, summarize_stage_budget
from quiet_swarm.protocol import build_board, extract_final_answer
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

STAGE3_CORE_POLICIES = (
    VANILLA_BROADCAST.name,
    BALANCED_SILENCE.name,
    "B1_rl_como_loo",
    "C2_rl_aodr_v2",
)

STAGE3_BABILONG_POLICIES = (
    *STAGE3_CORE_POLICIES,
    EXTRACTIVE_COMO_BABILONG.name,
    "C2_rl_aodr_v2_extractive",
)

STAGE3_ALL_POLICIES = STAGE3_BABILONG_POLICIES


def _stage3_policy_spec(policy_name: str) -> PolicyPromptSpec:
    if policy_name == VANILLA_BROADCAST.name:
        return VANILLA_BROADCAST
    if policy_name == BALANCED_SILENCE.name:
        return BALANCED_SILENCE
    if policy_name == EXTRACTIVE_COMO_BABILONG.name:
        return EXTRACTIVE_COMO_BABILONG
    if policy_name == "C2_rl_aodr_v2_extractive":
        return PolicyPromptSpec(
            name="C2_rl_aodr_v2_extractive",
            system_prompt=EXTRACTIVE_COMO_BABILONG.system_prompt,
            round1_directive=EXTRACTIVE_COMO_BABILONG.round1_directive,
            followup_round_directive=EXTRACTIVE_COMO_BABILONG.followup_round_directive,
            max_msg_tokens=EXTRACTIVE_COMO_BABILONG.max_msg_tokens,
            allow_silence=True,
            cluster="C2_rl_aodr_v2_extractive",
        )
    return PolicyPromptSpec(
        name=policy_name,
        system_prompt=BALANCED_SILENCE.system_prompt,
        round1_directive=BALANCED_SILENCE.round1_directive,
        followup_round_directive=BALANCED_SILENCE.followup_round_directive,
        max_msg_tokens=BALANCED_SILENCE.max_msg_tokens,
        allow_silence=True,
        cluster=policy_name,
    )


def _build_eval_tasks(
    repo_root: Path,
    *,
    n_mus_ans: int = 32,
    n_mus_abs_each: int = 10,
    n_gw: int = 24,
    n_lme: int = 24,
    n_babi_16k_each: int = 12,
    n_babi_64k: int = 10,
    n_babi_128k: int = 8,
) -> list[dict[str, Any]]:
    raw = repo_root / "data" / "raw_cache"

    mus_t3 = load_musique_split(
        raw / "bdsaglam__musique" / "musique_full_v1.0_dev.jsonl",
        source_split="dev",
        tier_filter="tier3_holdout",
    )
    gw_t3 = load_graphwalks(
        raw / "openai__graphwalks" / "graphwalks_128k_and_shorter.parquet",
        tier_filter="tier3_holdout",
    )
    lme_t3 = load_longmemeval_s(
        raw / "xiaowu0162__longmemeval-cleaned" / "longmemeval_s_cleaned.json",
        tier_filter="tier3_holdout",
    )

    mus_t3_pool = _build_musique_distractor_pool(mus_t3[:600])
    mus_ans_sel = _stratified_select([x for x in mus_t3 if x.answerable], n_mus_ans, salt="stage3_t3_ans")
    mus_abs_ans = _stratified_select([x for x in mus_t3 if x.answerable], n_mus_abs_each, salt="stage3_t3_abs")
    mus_abs_unans = _stratified_select([x for x in mus_t3 if not x.answerable], n_mus_abs_each, salt="stage3_t3_abs")
    gw_t3_sel = _stratified_select(gw_t3, n_gw, salt="stage3_t3_gw")
    lme_t3_sel = _stratified_select(lme_t3, n_lme, salt="stage3_t3_lme")

    # 2. Load 100% Unseen Zero-Shot BABILong splits (`tier3_zeroshot`)
    babi_root = raw / "RMT-team__babilong" / "data"
    babi_slices: list[tuple[list[Any], int]] = [
        (load_babilong_file(babi_root / "qa1" / "16k.json", task_name="qa1", length_label="16k", max_items=n_babi_16k_each), 16),
        (load_babilong_file(babi_root / "qa2" / "16k.json", task_name="qa2", length_label="16k", max_items=n_babi_16k_each), 16),
        (load_babilong_file(babi_root / "qa3" / "16k.json", task_name="qa3", length_label="16k", max_items=n_babi_16k_each), 16),
        (load_babilong_file(babi_root / "qa2" / "64k.json", task_name="qa2", length_label="64k", max_items=n_babi_64k), 64),
        (load_babilong_file(babi_root / "qa2" / "128k.json", task_name="qa2", length_label="128k", max_items=n_babi_128k), 128),
    ]

    eval_tasks: list[dict[str, Any]] = []
    for pol_name in STAGE3_CORE_POLICIES:
        spec = _stage3_policy_spec(pol_name)

        for g in (4, 16, 64):
            for it in mus_ans_sel:
                assert it.tier == "tier3_holdout"
                t = _make_task_dict(
                    it,
                    spec,
                    g_agents=g,
                    num_rounds=1,
                    allow_unanswerable_prompt=False,
                    distractor_pool=mus_t3_pool,
                )
                t["benchmark"] = "musique_ans"
                t["task_id"] = t["task_id"].replace("__musique__", "__musique_ans__")
                eval_tasks.append(t)

        for suffix, subset in (("ans", mus_abs_ans), ("unans", mus_abs_unans)):
            for it in subset:
                assert it.tier == "tier3_holdout"
                t = _make_task_dict(
                    it,
                    spec,
                    g_agents=16,
                    num_rounds=1,
                    allow_unanswerable_prompt=True,
                    distractor_pool=mus_t3_pool,
                )
                t["benchmark"] = "musique_abstention"
                t["task_id"] = t["task_id"].replace("__musique__", f"__musique_abstention_{suffix}__")
                eval_tasks.append(t)

        for g in (4, 16, 32):
            for it in gw_t3_sel:
                assert it.tier == "tier3_holdout"
                eval_tasks.append(
                    _make_task_dict(it, spec, g_agents=g, num_rounds=2, allow_unanswerable_prompt=False)
                )

        for g in (8, 32, 64):
            for it in lme_t3_sel:
                assert it.tier == "tier3_holdout"
                eval_tasks.append(
                    _make_task_dict(it, spec, g_agents=g, num_rounds=1, allow_unanswerable_prompt=False)
                )

    # (e) 100% Unseen Zero-Shot BABILong across BOTH natural and extractive prompts up to G=128!
    for pol_name in STAGE3_BABILONG_POLICIES:
        spec = _stage3_policy_spec(pol_name)
        for items, g in babi_slices:
            for it in items:
                assert it.tier == "tier3_zeroshot"
                eval_tasks.append(
                    _make_task_dict(it, spec, g_agents=g, num_rounds=1, allow_unanswerable_prompt=False)
                )

    seen_ids: set[str] = set()
    for t in eval_tasks:
        tid = str(t["task_id"])
        if tid in seen_ids:
            raise AssertionError(f"Duplicate task_id detected: {tid}")
        seen_ids.add(tid)
    return eval_tasks


def build_stage3_payloads(repo_root: Path, *, variant: str = "full") -> dict[str, Any]:
    """Build holdout and BABILong G=128 evaluation payloads, adapter maps, and cost estimate."""
    ckpt2 = repo_root / "checkpoints" / "ckpt_02_stage2" / "checkpoint_manifest.json"
    if not ckpt2.exists():
        raise RuntimeError(
            f"Missing prior checkpoint manifest: {ckpt2}"
        )

    out_dir = repo_root / "artifacts" / "stage3_payloads"
    out_dir.mkdir(parents=True, exist_ok=True)

    if variant == "lean":
        cfg = dict(n_mus_ans=20, n_mus_abs_each=6, n_gw=16, n_lme=16, n_babi_16k_each=8, n_babi_64k=8, n_babi_128k=6)
    else:
        cfg = dict(n_mus_ans=32, n_mus_abs_each=10, n_gw=24, n_lme=24, n_babi_16k_each=12, n_babi_64k=10, n_babi_128k=8)

    eval_tasks = _build_eval_tasks(repo_root, **cfg)
    eval_path = out_dir / f"stage3_eval_tier3_{variant}.jsonl"
    with eval_path.open("w", encoding="utf-8") as fh:
        for t in eval_tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    # Write adapter maps for BOTH model families
    for slug in ("qwen25_7b", "llama31_8b"):
        amap = {
            "B1_rl_como_loo": f"/vol/stage2/adapters/{slug}/B1_rl_como_loo",
            "C2_rl_aodr_v2": f"/vol/stage2/adapters/{slug}/C2_rl_aodr_v2",
            "C2_rl_aodr_v2_extractive": f"/vol/stage2/adapters/{slug}/C2_rl_aodr_v2",
        }
        (out_dir / f"{slug}_stage3_adapter_map.json").write_text(json.dumps(amap, indent=2), encoding="utf-8")

    def _estimate_variant(vcfg: dict[str, int], label_prefix: str) -> dict[str, Any]:
        n_pol = len(STAGE3_CORE_POLICIES)
        n_babi_pol = len(STAGE3_BABILONG_POLICIES)
        workloads = [
            *[
                estimate_eval_workload(
                    label=f"{label_prefix}_musique_ans_{vcfg['n_mus_ans']}q_G{g}",
                    gpu_type="H100",
                    n_queries=vcfg["n_mus_ans"],
                    g_agents=g,
                    n_policies=n_pol,
                    num_rounds=1,
                    avg_doc_tokens=2579.4 * max(1.0, g / 20.0),
                    expected_active_frac=0.30,
                    reader_mode="both",
                    overhead_multiplier=1.05,
                )
                for g in (4, 16, 64)
            ],
            estimate_eval_workload(
                label=f"{label_prefix}_musique_abs_{2 * vcfg['n_mus_abs_each']}q_G16",
                gpu_type="H100",
                n_queries=2 * vcfg["n_mus_abs_each"],
                g_agents=16,
                n_policies=n_pol,
                num_rounds=1,
                avg_doc_tokens=2579.4,
                expected_active_frac=0.30,
                reader_mode="both",
                overhead_multiplier=1.05,
            ),
            *[
                estimate_eval_workload(
                    label=f"{label_prefix}_graphwalks_{vcfg['n_gw']}q_T2_G{g}",
                    gpu_type="H100",
                    n_queries=vcfg["n_gw"],
                    g_agents=g,
                    n_policies=n_pol,
                    num_rounds=2,
                    avg_doc_tokens=16359.4,
                    expected_active_frac=0.35,
                    reader_mode="both",
                    overhead_multiplier=1.05,
                )
                for g in (4, 16, 32)
            ],
            *[
                estimate_eval_workload(
                    label=f"{label_prefix}_longmemeval_t3_{vcfg['n_lme']}q_G{g}",
                    gpu_type="H100",
                    n_queries=vcfg["n_lme"],
                    g_agents=g,
                    n_policies=n_pol,
                    num_rounds=1,
                    avg_doc_tokens=124189.6,
                    expected_active_frac=0.25,
                    reader_mode="both",
                    overhead_multiplier=1.05,
                )
                for g in (8, 32, 64)
            ],
            estimate_eval_workload(
                label=f"{label_prefix}_babilong_16k_{3 * vcfg['n_babi_16k_each']}q_G16_6pol",
                gpu_type="H100",
                n_queries=3 * vcfg["n_babi_16k_each"],
                g_agents=16,
                n_policies=n_babi_pol,
                num_rounds=1,
                avg_doc_tokens=16289.0,
                expected_active_frac=0.25,
                reader_mode="both",
                overhead_multiplier=1.05,
            ),
            estimate_eval_workload(
                label=f"{label_prefix}_babilong_64k_{vcfg['n_babi_64k']}q_G64_6pol",
                gpu_type="H100",
                n_queries=vcfg["n_babi_64k"],
                g_agents=64,
                n_policies=n_babi_pol,
                num_rounds=1,
                avg_doc_tokens=65000.0,
                expected_active_frac=0.25,
                reader_mode="both",
                overhead_multiplier=1.05,
            ),
            estimate_eval_workload(
                label=f"{label_prefix}_babilong_128k_{vcfg['n_babi_128k']}q_G128_6pol",
                gpu_type="H100",
                n_queries=vcfg["n_babi_128k"],
                g_agents=128,
                n_policies=n_babi_pol,
                num_rounds=1,
                avg_doc_tokens=130441.6,
                expected_active_frac=0.25,
                reader_mode="both",
                overhead_multiplier=1.05,
            ),
        ]
        per_model_eval = summarize_stage_budget(workloads, gpu_type="H100", num_container_starts=1, hard_cap_usd=17.94)
        n_tasks = (
            vcfg["n_mus_ans"] * 3 * n_pol
            + 2 * vcfg["n_mus_abs_each"] * n_pol
            + vcfg["n_gw"] * 3 * n_pol
            + vcfg["n_lme"] * 3 * n_pol
            + (3 * vcfg["n_babi_16k_each"] + vcfg["n_babi_64k"] + vcfg["n_babi_128k"]) * n_babi_pol
        )
        emp_eval_usd_per_model = round(max(float(per_model_eval["total_est_usd"]), n_tasks * 0.00335), 2)
        llama_train_usd = 1.95  # 2 methods (B1_rl_como_loo + C2_rl_aodr_v2) x 48 steps + HF weights fetch (~25 min)
        stage3_total_usd = round(llama_train_usd + 2.0 * emp_eval_usd_per_model, 2)
        stage3_total_min = round(25.5 + 2.0 * (emp_eval_usd_per_model / 0.07584), 1)
        return {
            "n_tasks_per_model": n_tasks,
            "llama31_8b_2method_train_suite": {"runtime_min": 25.5, "est_usd": llama_train_usd, "watchdog_usd": 2.90},
            "qwen25_7b_tier3_eval": {"runtime_min": round(emp_eval_usd_per_model / 0.07584, 1), "est_usd": emp_eval_usd_per_model, "watchdog_usd": round(emp_eval_usd_per_model * 1.25, 2)},
            "llama31_8b_tier3_eval": {"runtime_min": round(emp_eval_usd_per_model / 0.07584, 1), "est_usd": emp_eval_usd_per_model, "watchdog_usd": round(emp_eval_usd_per_model * 1.25, 2)},
            "stage3_total_runtime_min": stage3_total_min,
            "stage3_total_est_usd": stage3_total_usd,
            "stage3_hard_watchdog_usd": round(2.90 + 2.0 * round(emp_eval_usd_per_model * 1.25, 2), 2),
            "projected_cumulative_total_usd": round(12.06 + stage3_total_usd, 2),
            "projected_remaining_credits_usd": round(30.0 - (12.06 + stage3_total_usd), 2),
            "model_eval_breakdown": per_model_eval,
        }

    full_cfg = dict(n_mus_ans=32, n_mus_abs_each=10, n_gw=24, n_lme=24, n_babi_16k_each=12, n_babi_64k=10, n_babi_128k=8)
    lean_cfg = dict(n_mus_ans=20, n_mus_abs_each=6, n_gw=16, n_lme=16, n_babi_16k_each=8, n_babi_64k=8, n_babi_128k=6)

    proposal = {
        "modal_profile": os.environ.get("MODAL_PROFILE", "default"),
        "credits_total_usd": 30.0,
        "spent_cumulative_through_stage2_usd": 12.06,
        "remaining_credits_usd": 17.94,
        "working_ceiling_usd": 28.0,
        "models": [
            "Qwen/Qwen2.5-7B-Instruct",
            "NousResearch/Meta-Llama-3.1-8B-Instruct",
        ],
        "finalist_core_policies": list(STAGE3_CORE_POLICIES),
        "babilong_prompt_sensitivity_policies": list(STAGE3_BABILONG_POLICIES),
        "option_a_full_high_n_recommended": _estimate_variant(full_cfg, "S3_full"),
        "option_b_lean": _estimate_variant(lean_cfg, "S3_lean"),
    }
    prop_path = repo_root / "artifacts" / "stage3_modal_cost_proposal.json"
    prop_path.write_text(json.dumps(proposal, indent=2), encoding="utf-8")

    meta = {
        "variant": variant,
        "eval_path": str(eval_path),
        "n_eval_tasks_per_model": len(eval_tasks),
        "core_policies": list(STAGE3_CORE_POLICIES),
        "babilong_policies": list(STAGE3_BABILONG_POLICIES),
        "cost_proposal_path": str(prop_path),
    }
    (out_dir / f"stage3_payload_manifest_{variant}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _plot_stage3_publication(table: list[dict[str, Any]], out_png: Path, title_model: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    benches = [b for b in ("musique_ans", "graphwalks", "longmemeval_s", "babilong") if any(r["benchmark"] == b for r in table)]
    if not benches:
        return

    fig, axes = plt.subplots(len(benches), 3, figsize=(16.5, 4.0 * len(benches)), squeeze=False)
    colors = {
        "B0_vanilla_broadcast": "#7f7f7f",
        "B1b_balanced_silence": "#17becf",
        "B1_rl_como_loo": "#ff7f0e",
        "C2_rl_aodr_v2": "#2ca02c",
        "B1_babilong_extractive_como": "#1f77b4",
        "C2_rl_aodr_v2_extractive": "#9467bd",
    }
    all_g_rows = [r for r in table if r["reader_mode"] == "all_g"]

    for bi, bench in enumerate(benches):
        b_rows = [r for r in all_g_rows if r["benchmark"] == bench]
        pols = [p for p in STAGE3_ALL_POLICIES if any(r["policy_name"] == p for r in b_rows)]
        # Simpson's Paradox guard: within each (bench, G), require full rollout count before plotting.
        full_n_by_g: dict[int, int] = {}
        for r in b_rows:
            g_val = int(r["g_agents"])
            n_val = int(r.get("n_items", r.get("n_rollouts", 0)))
            full_n_by_g[g_val] = max(full_n_by_g.get(g_val, 0), n_val)
        omitted_partial: list[str] = []
        for pol in pols:
            pr_all = sorted([r for r in b_rows if r["policy_name"] == pol], key=lambda x: x["g_agents"])
            pr = [r for r in pr_all if int(r.get("n_items", r.get("n_rollouts", 0))) >= full_n_by_g.get(int(r["g_agents"]), 0)]
            if len(pr) < len(pr_all):
                tot_n = sum(int(r.get("n_items", r.get("n_rollouts", 0))) for r in pr_all)
                full_tot = sum(full_n_by_g.values())
                omitted_partial.append(f"{pol} (n={tot_n}/{full_tot})")
            if not pr:
                continue
            gs = [r["g_agents"] for r in pr]
            f1s = [r["mean_f1"] for r in pr]
            btoks = [r["mean_board_tokens"] for r in pr]
            p95s = [r["p95_barrier_ms"] / 1000.0 for r in pr]
            col = colors.get(pol, "#333333")
            lw = 2.6 if "C2_rl_aodr_v2" in pol else 1.6
            ls = "--" if "extractive" in pol else "-"
            axes[bi][0].plot(gs, f1s, marker="o", lw=lw, ls=ls, label=pol, color=col)
            axes[bi][1].plot(gs, btoks, marker="s", lw=lw, ls=ls, label=pol, color=col)
            axes[bi][2].plot(gs, p95s, marker="^", lw=lw, ls=ls, label=pol, color=col)

        tag = " (Unseen)" if bench in {"longmemeval_s", "babilong"} else " (Holdout)"
        partial_note = f" [omitted partial: {', '.join(omitted_partial)}]" if omitted_partial else ""
        axes[bi][0].set_title(f"{bench}{tag}: All-G F1 vs G", fontsize=10)
        if partial_note:
            axes[bi][0].text(
                0.01,
                0.02,
                partial_note.strip(),
                transform=axes[bi][0].transAxes,
                fontsize=7.2,
                color="#444444",
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc", "pad": 2},
            )
        axes[bi][0].set_xlabel("Swarm Size G")
        axes[bi][0].set_ylabel("Mean F1")
        axes[bi][0].grid(True, alpha=0.3)

        axes[bi][1].set_title(f"{bench}: Shared Board Tokens |B| vs G", fontsize=10)
        axes[bi][1].set_xlabel("Swarm Size G")
        axes[bi][1].set_ylabel("Board Tokens")
        axes[bi][1].grid(True, alpha=0.3)

        axes[bi][2].set_title(f"{bench}: p95 Barrier Wall-Clock Latency (s)", fontsize=10)
        axes[bi][2].set_xlabel("Swarm Size G")
        axes[bi][2].set_ylabel("p95 Barrier (s)")
        axes[bi][2].grid(True, alpha=0.3)
        axes[bi][2].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)

    fig.suptitle(f"Holdout Scaling Curves ({title_model} on H100 vLLM APC)", fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 0.88, 0.97])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _write_stage3_audit_pack(
    out_md: Path,
    records: list[RolloutRecord],
    raw_by_key: dict[tuple[str, str, int, str], dict[str, Any]],
    *,
    title_model: str,
) -> None:
    lines = [
        f"# Holdout Raw Transcript Pack ({title_model})",
        "",
        "> Unedited side-by-side comparisons on held-out and unseen `BABILong` (`G=16..128`) queries.",
        "",
    ]
    all_g = [r for r in records if r.reader_mode == "all_g"]
    idx_map: dict[tuple[str, int, str], dict[str, RolloutRecord]] = defaultdict(dict)
    for r in all_g:
        idx_map[(r.benchmark, r.g_agents, r.item_id)][r.policy_name] = r

    chosen: list[tuple[str, int, str]] = []
    for bench, target_g, count in (
        ("musique_ans", 64, 4),
        ("graphwalks", 32, 4),
        ("longmemeval_s", 64, 4),
        ("babilong", 16, 4),
        ("babilong", 64, 2),
        ("babilong", 128, 2),
    ):
        cands = [k for k in sorted(idx_map) if k[0] == bench and k[1] == target_g and "C2_rl_aodr_v2" in idx_map[k]]
        cands.sort(
            key=lambda k: (
                idx_map[k]["C2_rl_aodr_v2"].mean_f1 - idx_map[k].get("B1b_balanced_silence", idx_map[k]["C2_rl_aodr_v2"]).mean_f1
            ),
            reverse=True,
        )
        picks = cands[: count // 2] + cands[-(count - count // 2) :] if len(cands) >= count else cands
        chosen.extend(picks)

    for i, (bench, g, item_id) in enumerate(chosen, 1):
        pmap = idx_map[(bench, g, item_id)]
        any_raw = raw_by_key.get((bench, "C2_rl_aodr_v2", g, item_id), {})
        q_txt = str(any_raw.get("question", ""))[:220]
        gold = (any_raw.get("task_meta") or {}).get("answers_gold", [])
        pols_show = STAGE3_BABILONG_POLICIES if bench == "babilong" else STAGE3_CORE_POLICIES
        lines.append(f"## [{i}] `{bench}` | `{item_id}` | `G={g}`")
        lines.append(f"- **Question:** {q_txt}")
        lines.append(f"- **Gold:** `{gold}`")
        for pol in pols_show:
            r = pmap.get(pol)
            if not r:
                continue
            lines.append(
                f"  - **`{pol}`:** `F1={r.mean_f1:.3f}`, `TSR={r.true_silence_rate}`, `FSR={r.false_silence_rate}`, "
                f"`BoardTok={r.board_tokens_total}`, `Barrier={sum(r.round_barrier_ms) + r.answer_barrier_ms:.0f}ms`"
            )
            ev_m = [m for m in r.messages if m.oracle_has_evidence][:1]
            if ev_m:
                lines.append(
                    f"    - Ev Agent {ev_m[0].agent_idx} ({ev_m[0].silence_status.value}): "
                    f"`{ev_m[0].raw_text[:200].replace(chr(10), ' ')}`"
                )
            if r.answers:
                lines.append(f"    - Ans[0]: `{r.answers[0].extracted_answer[:140].replace(chr(10), ' ')}`")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def analyze_stage3_results(
    repo_root: Path,
    raw_eval_jsonl: Path,
    *,
    run_id: str,
    model_slug: str,
    title_model: str = "",
) -> dict[str, Any]:
    """Ingest holdout and BABILong results, run 5,000-resample paired bootstrap, and render plots."""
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
                    metadata={"leaky_silence_rate": conf["leaky_silence_rate"], "answerable": ans_flag},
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
                    metadata={"answerable": ans_flag},
                )
            )

    with TraceStore(db_path, jsonl_path) as store:
        store.append_many(all_records)

    grouped: dict[tuple[str, str, str, int], list[RolloutRecord]] = defaultdict(list)
    babi_by_cat: dict[tuple[str, str, str], list[RolloutRecord]] = defaultdict(list)
    for r in all_records:
        grouped[(r.benchmark, r.reader_mode, r.policy_name, r.g_agents)].append(r)
        if r.benchmark == "babilong":
            babi_by_cat[(r.reader_mode, r.policy_name, r.category)].append(r)

    table = [
        {"benchmark": b, "reader_mode": rm, "policy_name": pol, "g_agents": g, **summarize_rollouts(recs)}
        for (b, rm, pol, g), recs in sorted(grouped.items())
    ]
    babi_table = [
        {"reader_mode": rm, "policy_name": pol, "category": cat, **summarize_rollouts(recs)}
        for (rm, pol, cat), recs in sorted(babi_by_cat.items())
    ]

    paired: dict[str, Any] = {}
    for bench in sorted({r.benchmark for r in all_records}):
        for rm in ("all_g", "one_reader"):
            for cand in ("C2_rl_aodr_v2", "C2_rl_aodr_v2_extractive", "B1_rl_como_loo"):
                cand_map = {
                    (r.item_id, r.g_agents, bool(r.metadata.get("answerable", True))): r
                    for r in all_records
                    if r.benchmark == bench and r.reader_mode == rm and r.policy_name == cand
                }
                if not cand_map:
                    continue
                for base in STAGE3_ALL_POLICIES:
                    if base == cand:
                        continue
                    b_map = {
                        (r.item_id, r.g_agents, bool(r.metadata.get("answerable", True))): r
                        for r in all_records
                        if r.benchmark == bench and r.reader_mode == rm and r.policy_name == base
                    }
                    keys = sorted(set(cand_map) & set(b_map))
                    if len(keys) >= 5:
                        paired[f"{bench}__{rm}__{cand}_vs_{base}"] = paired_bootstrap_ci(
                            [b_map[k].mean_f1 for k in keys],
                            [cand_map[k].mean_f1 for k in keys],
                            n_resamples=5000,
                        ).to_dict()

    out = {
        "run_id": run_id,
        "model_slug": model_slug,
        "n_records": len(all_records),
        "scaling_table": table,
        "babilong_category_table": babi_table,
        "paired_bootstrap": paired,
    }
    (art_dir / f"{run_id}_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    _plot_stage3_publication(table, art_dir / "plots" / f"{run_id}_scaling.png", title_model or model_slug)
    _write_stage3_audit_pack(
        art_dir / f"{run_id}_raw_transcript_audit_pack.md",
        all_records,
        raw_by_key,
        title_model=title_model or model_slug,
    )
    return out
