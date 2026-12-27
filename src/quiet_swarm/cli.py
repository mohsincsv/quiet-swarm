"""`qswarm` CLI: seal splits, run pre-flight numerical probes, estimate Modal costs, query traces, verify checkpoints."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from quiet_swarm.benchmarks.registry import seal_all_community_splits
from quiet_swarm.checkpoints import verify_all_checkpoints
from quiet_swarm.cost_model import estimate_eval_workload, summarize_stage_budget
from quiet_swarm.credit.variance_probe import run_credit_variance_diagnostic
from quiet_swarm.reporting.eval_card import build_eval_card
from quiet_swarm.rl.sanity_probes import (
    run_engine_kl_drift_probe,
    run_four_mask_gradient_linearity_probe,
    run_pristine_lora_sync_probe,
)
from quiet_swarm.runners.mve0 import (
    build_mve0_lean_payloads,
    calibrate_and_build_gate_replay,
    ingest_and_analyze_mve0,
)
from quiet_swarm.runners.stage2 import analyze_stage2_results, build_stage2_payloads
from quiet_swarm.runners.stage3 import analyze_stage3_results, build_stage3_payloads
from quiet_swarm.telemetry.trace_store import TraceStore


def _repo_root() -> Path:
    return Path.cwd()


def cmd_seal_splits(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    summary = seal_all_community_splits(root)
    print(json.dumps(summary["benchmarks"], indent=2))
    print(f"Sealed manifests written to {root / 'data' / 'manifests'}")
    return 0


def cmd_run_probes(args: argparse.Namespace) -> int:
    import torch

    lin_bf16_fp32 = run_four_mask_gradient_linearity_probe(dtype=torch.bfloat16, fp32_logprob_reduction=True)
    lin_fp32 = run_four_mask_gradient_linearity_probe(dtype=torch.float32, fp32_logprob_reduction=True)
    lora_sync = run_pristine_lora_sync_probe(num_steps=50, step_scale=1e-4, threshold=1e-4)
    kl_clean = run_engine_kl_drift_probe(torch.tensor([-1.2, -2.5, -0.7]), torch.tensor([-1.205, -2.495, -0.703]))
    var_g16 = run_credit_variance_diagnostic(g_agents=16, n_rollouts=4, k_evidence=2, num_trials=400, seed=42)
    var_g64 = run_credit_variance_diagnostic(g_agents=64, n_rollouts=4, k_evidence=2, num_trials=200, seed=43)

    report = {
        "four_mask_gradient_linearity_bf16_fp32reduce": lin_bf16_fp32.to_dict(),
        "four_mask_gradient_linearity_fp32": lin_fp32.to_dict(),
        "pristine_lora_sync_50_steps": lora_sync.to_dict(),
        "engine_kl_drift_sanity": kl_clean.to_dict(),
        "credit_variance_diagnostic_g16": asdict(var_g16),
        "credit_variance_diagnostic_g64": asdict(var_g64),
        "all_preflight_gates_passed": bool(lin_bf16_fp32.passed and lin_fp32.passed and lora_sync.passed and kl_clean.passed),
    }

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_preflight_gates_passed"] else 1


def cmd_estimate_cost(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    summary_path = root / "data" / "manifests" / "SEALED_SPLITS_SUMMARY.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Run `qswarm seal-splits` first; missing {summary_path}")

    sealed = json.loads(summary_path.read_text(encoding="utf-8"))["benchmarks"]
    mus_dev_tok = float(sealed["musique"]["tier2_dev"]["tokens_mean"])
    lme_dev_tok = float(sealed["longmemeval_s"]["tier2_dev"]["tokens_mean"])
    gw_dev_tok = float(sealed["graphwalks"]["tier2_dev"]["tokens_mean"])

    lean_workloads = [
        *[
            estimate_eval_workload(
                label=f"MVE0_lean_musique_dev_24q_G{g}",
                gpu_type=args.gpu,
                n_queries=24,
                g_agents=g,
                n_policies=3,
                num_rounds=1,
                avg_doc_tokens=mus_dev_tok * max(1.0, g / 20.0),
                expected_active_frac=0.55,
                reader_mode="both",
            )
            for g in (4, 8, 16, 32, 64)
        ],
        *[
            estimate_eval_workload(
                label=f"MVE0_lean_longmemeval_s_dev_10q_G{g}",
                gpu_type=args.gpu,
                n_queries=10,
                g_agents=g,
                n_policies=3,
                num_rounds=1,
                avg_doc_tokens=lme_dev_tok,
                expected_active_frac=0.50,
                reader_mode="both",
            )
            for g in (8, 16, 32, 64)
        ],
        *[
            estimate_eval_workload(
                label=f"MVE0_lean_graphwalks_dev_16q_T2_G{g}",
                gpu_type=args.gpu,
                n_queries=16,
                g_agents=g,
                n_policies=3,
                num_rounds=2,
                avg_doc_tokens=gw_dev_tok,
                expected_active_frac=0.45,
                reader_mode="both",
            )
            for g in (4, 16, 32)
        ],
    ]

    workloads = [
        *[
            estimate_eval_workload(
                label=f"MVE0_musique_dev_40q_G{g}",
                gpu_type=args.gpu,
                n_queries=40,
                g_agents=g,
                n_policies=3,
                num_rounds=1,
                avg_doc_tokens=mus_dev_tok * max(1.0, g / 20.0),
                expected_active_frac=0.55,
                reader_mode="both",
            )
            for g in (4, 8, 16, 32, 64)
        ],
        *[
            estimate_eval_workload(
                label=f"MVE0_longmemeval_s_dev_20q_G{g}",
                gpu_type=args.gpu,
                n_queries=20,
                g_agents=g,
                n_policies=3,
                num_rounds=1,
                avg_doc_tokens=lme_dev_tok,
                expected_active_frac=0.50,
                reader_mode="both",
            )
            for g in (8, 16, 32, 64)
        ],
        *[
            estimate_eval_workload(
                label=f"MVE0_graphwalks_dev_30q_T2_G{g}",
                gpu_type=args.gpu,
                n_queries=30,
                g_agents=g,
                n_policies=3,
                num_rounds=2,
                avg_doc_tokens=gw_dev_tok,
                expected_active_frac=0.45,
                reader_mode="both",
            )
            for g in (4, 16, 32)
        ],
    ]

    mve0_lean_budget = summarize_stage_budget(
        lean_workloads,
        gpu_type=args.gpu,
        num_container_starts=1,
        hard_cap_usd=35.0,
    )
    mve0_budget = summarize_stage_budget(
        workloads,
        gpu_type=args.gpu,
        num_container_starts=1,
        hard_cap_usd=35.0,
    )

    full_project_plan = {
        "hard_cap_usd": 35.0,
        "sealed_token_means": {
            "musique_tier2_dev": mus_dev_tok,
            "longmemeval_s_tier2_dev": lme_dev_tok,
            "graphwalks_tier2_dev": gw_dev_tok,
            "babilong_tier3_zeroshot": float(sealed["babilong"]["tier3_zeroshot"]["tokens_mean"]),
        },
        "stage1_mve0_option_a_lean_recommended": mve0_lean_budget,
        "stage1_mve0_option_b_expanded": mve0_budget,
        "projected_downstream_reserve_usd": {
            "stage2_2d_map_rl_and_sft_confrontation": {"est_runtime_hours": "2.0 - 2.8 hrs (1x H100)", "est_usd": "9.10 - 12.75"},
            "stage3_cross_model_tier3_blind_and_babilong_128": {"est_runtime_hours": "1.3 - 1.9 hrs (1x H100)", "est_usd": "5.90 - 8.65"},
            "projected_cumulative_total_option_a_usd": f"{mve0_lean_budget['total_est_usd'] + 15.0:.2f} - {mve0_lean_budget['total_est_usd'] + 21.4:.2f} (<= $35.00 cap)",
            "projected_cumulative_total_option_b_usd": f"{mve0_budget['total_est_usd'] + 15.0:.2f} - {mve0_budget['total_est_usd'] + 21.4:.2f} (<= $35.00 cap)",
        },
    }

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(full_project_plan, indent=2), encoding="utf-8")
    print(json.dumps(full_project_plan, indent=2))
    return 0


def cmd_query_traces(args: argparse.Namespace) -> int:
    with TraceStore(args.db) as store:
        rows = store.query(args.sql)
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    return 0


def cmd_verify_checkpoints(args: argparse.Namespace) -> int:
    ok, errs = verify_all_checkpoints(Path(args.root).resolve())
    if ok:
        print("OK: All checkpoint manifests and SHA-256 digests verified.")
        return 0
    for e in errs:
        print(f"ERROR: {e}")
    return 1


def cmd_run_mve0(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    payload_dir = root / "artifacts" / "mve0_payloads"
    raw_dir = root / "artifacts" / "mve0_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "prepare":
        meta = build_mve0_lean_payloads(root)
        print(json.dumps(meta, indent=2))
        return 0

    if args.phase == "calibrate":
        raw_main = raw_dir / "mve0_main_raw.jsonl"
        replay_in = payload_dir / "gates_replay.jsonl"
        cal = calibrate_and_build_gate_replay(raw_main, replay_in)
        print(json.dumps(cal, indent=2))
        return 0

    if args.phase == "analyze":
        raw_main = raw_dir / "mve0_main_raw.jsonl"
        raw_gates = raw_dir / "mve0_gates_raw.jsonl"
        summary = ingest_and_analyze_mve0(
            root,
            raw_main,
            raw_gates if raw_gates.exists() else None,
            run_id=args.run_id,
        )
        print(json.dumps({"kill_bar_check": summary["kill_bar_check"], "n_rollout_records": summary["n_rollout_records"]}, indent=2))
        return 0

    raise ValueError(f"Unsupported local phase '{args.phase}'. Use prepare | calibrate | analyze.")


def cmd_run_stage2(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    if args.phase == "prepare":
        meta = build_stage2_payloads(root)
        print(json.dumps(meta, indent=2))
        return 0
    if args.phase == "analyze":
        raw_eval = root / "artifacts" / "stage2_raw" / f"{args.run_id}_eval_raw.jsonl"
        out = analyze_stage2_results(root, raw_eval, run_id=args.run_id)
        print(json.dumps({"n_records": out["n_records"], "n_paired": len(out["paired_bootstrap"])}, indent=2))
        return 0
    raise ValueError(f"Unsupported stage2 phase '{args.phase}'")


def cmd_run_stage3(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    if args.phase == "prepare":
        meta = build_stage3_payloads(root, variant=args.variant)
        print(json.dumps(meta, indent=2))
        return 0
    if args.phase == "analyze":
        raw_eval = root / "artifacts" / "stage3_raw" / f"{args.run_id}_eval_raw.jsonl"
        out = analyze_stage3_results(
            root,
            raw_eval,
            run_id=args.run_id,
            model_slug=args.model_slug,
            title_model=args.title_model,
        )
        print(json.dumps({"n_records": out["n_records"], "n_paired": len(out["paired_bootstrap"])}, indent=2))
        return 0
    raise ValueError(f"Unsupported stage3 phase '{args.phase}'")


def cmd_build_eval_card(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    card = build_eval_card(root)
    print(json.dumps({"eval_card_path": str(root / "EVAL_CARD.md"), "total_usd": card["compute_ledger_usd"]["total_usd"]}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qswarm", description="quiet-swarm diagnostics & telemetry CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_seal = sub.add_parser("seal-splits", help="Download and seal community benchmark split manifests")
    p_seal.add_argument("--root", default=str(_repo_root()))
    p_seal.set_defaults(func=cmd_seal_splits)

    p_probe = sub.add_parser("run-probes", help="Run numerical RL gradient/sync probes and credit variance diagnostic")
    p_probe.add_argument("--out", default="artifacts/stage0_preflight_probes.json")
    p_probe.set_defaults(func=cmd_run_probes)

    p_cost = sub.add_parser("estimate-cost", help="Estimate Modal GPU runtime and cost from sealed splits")
    p_cost.add_argument("--root", default=str(_repo_root()))
    p_cost.add_argument("--gpu", default="H100", choices=["H100", "A100-80GB", "L40S"])
    p_cost.add_argument("--out", default="artifacts/stage0_modal_cost_proposal.json")
    p_cost.set_defaults(func=cmd_estimate_cost)

    p_query = sub.add_parser("query", help="Run read-only SQL over a rollout trace SQLite database")
    p_query.add_argument("--db", required=True)
    p_query.add_argument("--sql", required=True)
    p_query.set_defaults(func=cmd_query_traces)

    p_ver = sub.add_parser("verify-checkpoints", help="Verify SHA-256 checkpoint manifests")
    p_ver.add_argument("--root", default=str(_repo_root()))
    p_ver.set_defaults(func=cmd_verify_checkpoints)

    p_mve = sub.add_parser("run-mve0", help="Baseline silence falsification payload prep, gate calibration, and analysis")
    p_mve.add_argument("--phase", required=True, choices=["prepare", "calibrate", "analyze"])
    p_mve.add_argument("--root", default=str(_repo_root()))
    p_mve.add_argument("--run-id", default="mve0_qwen25_7b")
    p_mve.set_defaults(func=cmd_run_mve0)

    p_s2 = sub.add_parser("run-stage2", help="Post-training payload prep and dev-split evaluation analysis")
    p_s2.add_argument("--phase", required=True, choices=["prepare", "analyze"])
    p_s2.add_argument("--root", default=str(_repo_root()))
    p_s2.add_argument("--run-id", default="stage2_qwen25_7b")
    p_s2.set_defaults(func=cmd_run_stage2)

    p_s3 = sub.add_parser("run-stage3", help="Cross-model holdout and zero-shot BABILong payload prep and analysis")
    p_s3.add_argument("--phase", required=True, choices=["prepare", "analyze"])
    p_s3.add_argument("--root", default=str(_repo_root()))
    p_s3.add_argument("--variant", default="full", choices=["full", "lean"])
    p_s3.add_argument("--run-id", default="stage3_qwen25_7b")
    p_s3.add_argument("--model-slug", default="qwen25_7b")
    p_s3.add_argument("--title-model", default="")
    p_s3.set_defaults(func=cmd_run_stage3)

    p_card = sub.add_parser("build-eval-card", help="Generate cross-model benchmark summary tables and plots")
    p_card.add_argument("--root", default=str(_repo_root()))
    p_card.set_defaults(func=cmd_build_eval_card)

    ns = parser.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main())
