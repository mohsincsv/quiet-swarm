"""Bottom-up Modal GPU runtime and dollar cost estimator using real token counts & Modal rates."""

from __future__ import annotations

from dataclasses import asdict, dataclass

# Exact Modal per-second GPU rates (verified Dec 2026) + ~6% CPU/RAM container overhead buffer
MODAL_GPU_SPECS: dict[str, dict[str, float]] = {
    "H100": {
        "usd_per_sec": 0.001192 * 1.06,  # ~$4.55/hr incl. container CPU/RAM
        "usd_per_hr": 4.29 * 1.06,
        "prefill_tok_per_sec_8b": 42_000.0,  # conservative vLLM FP16/BF16 7-8B prefill tok/s
        "decode_tok_per_sec_8b": 3_200.0,   # conservative continuous-batched 7-8B decode tok/s
        "cold_start_sec": 95.0,
    },
    "A100-80GB": {
        "usd_per_sec": 0.000747 * 1.06,  # ~$2.85/hr incl. container CPU/RAM
        "usd_per_hr": 2.69 * 1.06,
        "prefill_tok_per_sec_8b": 22_000.0,
        "decode_tok_per_sec_8b": 1_800.0,
        "cold_start_sec": 95.0,
    },
    "L40S": {
        "usd_per_sec": 0.000553 * 1.06,  # ~$2.11/hr incl. container CPU/RAM
        "usd_per_hr": 1.99 * 1.06,
        "prefill_tok_per_sec_8b": 16_000.0,
        "decode_tok_per_sec_8b": 1_300.0,
        "cold_start_sec": 95.0,
    },
}


@dataclass
class WorkloadEstimate:
    label: str
    gpu_type: str
    n_queries: int
    g_agents: int
    n_policies: int
    num_rounds: int
    avg_doc_tokens: float
    avg_msg_tokens: float
    expected_active_frac: float
    reader_mode: str
    est_uncached_prefill_tokens: int
    est_decode_tokens: int
    est_runtime_minutes: float
    est_usd: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def estimate_eval_workload(
    *,
    label: str,
    gpu_type: str = "H100",
    n_queries: int,
    g_agents: int,
    n_policies: int,
    num_rounds: int = 1,
    avg_doc_tokens: float,
    avg_msg_tokens: float = 96.0,
    expected_active_frac: float = 0.55,
    avg_answer_tokens: float = 32.0,
    reader_mode: str = "both",  # "all_g" | "one_reader" | "both"
    overhead_multiplier: float = 1.30,
) -> WorkloadEstimate:
    """Compute conservative bottom-up GPU runtime & USD estimate for a swarm evaluation slice."""
    if gpu_type not in MODAL_GPU_SPECS:
        raise KeyError(f"Unknown gpu_type '{gpu_type}'. Choices: {sorted(MODAL_GPU_SPECS)}")
    spec = MODAL_GPU_SPECS[gpu_type]

    # Round 1 prefill: full document L + ~180 prompt overhead tokens per agent
    r1_prefill = avg_doc_tokens + g_agents * 180.0
    # Active speakers emit avg_msg_tokens; silent emit 1 token
    active_agents = max(1.0, g_agents * expected_active_frac)
    board_tokens = active_agents * avg_msg_tokens
    r1_decode = active_agents * avg_msg_tokens + (g_agents - active_agents) * 2.0

    # Extra multi-round prefill/decode if num_rounds > 1 (Hot-Shard APC: only board is uncached!)
    extra_rounds = max(0, num_rounds - 1)
    multi_r_prefill = extra_rounds * g_agents * (board_tokens + 64.0)
    multi_r_decode = extra_rounds * r1_decode

    # Round 2 answer phase under Hot-Shard APC
    if reader_mode == "all_g":
        ans_prefill = g_agents * (board_tokens + 96.0)
        ans_decode = g_agents * avg_answer_tokens
    elif reader_mode == "one_reader":
        ans_prefill = board_tokens + 128.0
        ans_decode = avg_answer_tokens
    else:  # "both": All-G plus 1-Reader reuse
        ans_prefill = (g_agents + 1) * (board_tokens + 96.0)
        ans_decode = (g_agents + 1) * avg_answer_tokens

    per_query_prefill = r1_prefill + multi_r_prefill + ans_prefill
    per_query_decode = r1_decode + multi_r_decode + ans_decode

    total_prefill = int(round(per_query_prefill * n_queries * n_policies))
    total_decode = int(round(per_query_decode * n_queries * n_policies))

    compute_sec = (
        total_prefill / spec["prefill_tok_per_sec_8b"]
        + total_decode / spec["decode_tok_per_sec_8b"]
    ) * overhead_multiplier
    est_usd = compute_sec * spec["usd_per_sec"]

    return WorkloadEstimate(
        label=label,
        gpu_type=gpu_type,
        n_queries=n_queries,
        g_agents=g_agents,
        n_policies=n_policies,
        num_rounds=num_rounds,
        avg_doc_tokens=round(avg_doc_tokens, 1),
        avg_msg_tokens=avg_msg_tokens,
        expected_active_frac=expected_active_frac,
        reader_mode=reader_mode,
        est_uncached_prefill_tokens=total_prefill,
        est_decode_tokens=total_decode,
        est_runtime_minutes=round(compute_sec / 60.0, 2),
        est_usd=round(est_usd, 3),
    )


def summarize_stage_budget(
    workloads: list[WorkloadEstimate],
    *,
    gpu_type: str = "H100",
    num_container_starts: int = 1,
    hard_cap_usd: float = 35.0,
) -> dict[str, object]:
    """Aggregate workload rows + cold-start overhead and verify cap compliance."""
    spec = MODAL_GPU_SPECS[gpu_type]
    cold_sec = num_container_starts * spec["cold_start_sec"]
    cold_usd = cold_sec * spec["usd_per_sec"]

    total_min = sum(w.est_runtime_minutes for w in workloads) + (cold_sec / 60.0)
    total_usd = sum(w.est_usd for w in workloads) + cold_usd
    return {
        "gpu_type": gpu_type,
        "num_workloads": len(workloads),
        "cold_start_minutes": round(cold_sec / 60.0, 2),
        "cold_start_usd": round(cold_usd, 3),
        "total_runtime_minutes": round(total_min, 2),
        "total_est_usd": round(total_usd, 2),
        "hard_cap_usd": hard_cap_usd,
        "within_cap": total_usd <= hard_cap_usd,
        "workloads": [w.to_dict() for w in workloads],
    }
