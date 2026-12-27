"""Modal GPU inference & telemetry runner for quiet-swarm (vol: quiet-swarm-vol).

HARD GOVERNANCE:
  - Never invoke this app for paid GPU runs without explicit confirmation of estimated runtime & USD.
  - Every remote GPU function enforces a hard wall-clock USD watchdog (`max_run_usd`) that halts
    execution cleanly and flushes partial traces before exceeding the approved ceiling.
  - Payloads are staged on `quiet-swarm-vol` as JSONL (avoiding gRPC message-size limits on
    124k-token LongMemEval-S shards) and outputs flush/commit periodically for crash-safe resume.
  - Records real vLLM Automatic Prefix Caching (`enable_prefix_caching=True`) telemetry:
    exact `num_cached_tokens`, exact `common_prefix_tokens` verification, uncached prefill tokens,
    step-0 `<SILENT/>` probability for B2 Logprob-Gate calibration, and max-agent barrier latency.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "quiet-swarm"
VOLUME_NAME = "quiet-swarm-vol"
MOUNT_DIR = "/vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm==0.9.2",
        "transformers>=4.51.0,<4.54.0",
        "peft>=0.14.0",
        "accelerate>=1.2.0",
        "huggingface_hub>=0.28.0",
        "numpy>=1.26.0",
        "scipy>=1.12.0",
    )
    .env(
        {
            "HF_HOME": f"{MOUNT_DIR}/hf_cache",
            "VLLM_USAGE_STATS_DISABLED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)


def _common_prefix_len(a: list[int] | None, b: list[int] | None) -> int:
    if not a or not b:
        return 0
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _extract_silent_step0_prob(output_obj: Any, tokenizer: Any) -> float | None:
    """Extract step-0 probability mass on `<SILENT/>` (or `<` leading token) from vLLM logprobs."""
    if not getattr(output_obj, "outputs", None):
        return None
    seq = output_obj.outputs[0]
    if not getattr(seq, "logprobs", None) or len(seq.logprobs) == 0:
        return None
    step0 = seq.logprobs[0]
    if not step0:
        return None
    silent_ids = tokenizer.encode("<SILENT/>", add_special_tokens=False)
    best_p = 0.0
    if silent_ids and silent_ids[0] in step0:
        best_p = max(best_p, float(math.exp(max(-30.0, step0[silent_ids[0]].logprob))))
    for tok_id, lp_obj in step0.items():
        txt = (getattr(lp_obj, "decoded_token", None) or tokenizer.decode([tok_id])).strip().lower()
        if txt in {"<", "<silent", "<silent/>", "<silent>", "silent"}:
            best_p = max(best_p, float(math.exp(max(-30.0, lp_obj.logprob))))
    return best_p


def _extract_vllm_request_telemetry(
    req_out: Any,
    prior_prompt_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Read genuine vLLM APC prefix-cache hits, exact token prefix match, decode count, and latency."""
    p_ids = list(getattr(req_out, "prompt_token_ids", None) or [])
    prompt_len = len(p_ids)
    raw_cached = getattr(req_out, "num_cached_tokens", None)
    cached = int(raw_cached) if raw_cached is not None else 0
    common_pref = _common_prefix_len(prior_prompt_ids, p_ids) if prior_prompt_ids is not None else 0
    uncached = max(0, prompt_len - cached)
    gen_tokens = len(req_out.outputs[0].token_ids) if getattr(req_out, "outputs", None) else 0
    metrics = getattr(req_out, "metrics", None)
    latency_ms = 0.0
    if metrics is not None:
        arrival = getattr(metrics, "arrival_time", None)
        finished = getattr(metrics, "finished_time", None)
        if arrival is not None and finished is not None:
            latency_ms = max(0.0, (finished - arrival) * 1000.0)
    return {
        "prompt_tokens": prompt_len,
        "cached_prefill_tokens": cached,
        "common_prefix_tokens": common_pref,
        "uncached_prefill_tokens": uncached,
        "gen_tokens": gen_tokens,
        "latency_ms": latency_ms,
        "_prompt_ids": p_ids,
    }


def _truncate_text_to_tokens(tokenizer: Any, text: str, max_tokens: int) -> tuple[str, bool]:
    """Deterministically cap a shard text so Round 1 + Board + Answer never overflow max_model_len."""
    if max_tokens <= 256:
        max_tokens = 256
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text, False
    # Keep first half + last half (middle truncation preserves opening & most recent turns!)
    half = max_tokens // 2
    kept = ids[:half] + ids[-(max_tokens - half) :]
    return tokenizer.decode(kept, skip_special_tokens=True), True


def _load_completed_ids(out_path: Path) -> set[str]:
    done: set[str] = set()
    if not out_path.exists():
        return done
    with out_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                tid = obj.get("task_id") or (obj.get("task_meta") or {}).get("task_id")
                if tid:
                    done.add(str(tid))
            except Exception:
                continue
    return done


@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=3600,
    volumes={MOUNT_DIR: vol},
)
def run_mve_eval_batch(
    payload_relpath: str,
    *,
    model_id: str,
    max_run_usd: float = 3.0,
    usd_per_sec: float = 0.001264,
    temperature: float = 0.0,
    max_model_len: int = 32768,
    enable_prefix_caching: bool = True,
    output_relpath: str = "runs/mve0_raw.jsonl",
    commit_every: int = 20,
    return_sample_records: int = 0,
) -> dict[str, Any]:
    """Execute a real vLLM APC swarm evaluation batch on H100 from a volume-staged JSONL payload."""
    from vllm import LLM, SamplingParams

    start_wall = time.perf_counter()
    max_wall_sec = max(90.0, (max_run_usd / usd_per_sec) * 0.92)
    vol.reload()

    payload_path = Path(MOUNT_DIR) / payload_relpath
    if not payload_path.exists():
        raise FileNotFoundError(f"Payload file missing on volume: {payload_path}")

    tasks: list[dict[str, Any]] = []
    with payload_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                tasks.append(json.loads(line))

    out_path = Path(MOUNT_DIR) / output_relpath
    out_path.parent.mkdir(parents=True, exist_ok=True)
    already_done = _load_completed_ids(out_path)
    pending_tasks = [t for t in tasks if str(t.get("task_id", "")) not in already_done]

    t_init0 = time.perf_counter()
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        enable_prefix_caching=enable_prefix_caching,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.90,
        trust_remote_code=False,
    )
    init_sec = time.perf_counter() - t_init0
    tokenizer = llm.get_tokenizer()

    completed_this_call = 0
    halted_by_watchdog = False
    sample_records: list[dict[str, Any]] = []

    for task in pending_tasks:
        elapsed = time.perf_counter() - start_wall
        if elapsed >= max_wall_sec:
            halted_by_watchdog = True
            break

        task_id = str(task["task_id"])
        g_agents = int(task["g_agents"])
        num_rounds = int(task.get("num_rounds", 1))
        max_msg_tokens = int(task.get("max_msg_tokens", 128))
        system_prompt = task["system_prompt"]
        r1_directive = task["round1_directive"]
        followup_directive = task["followup_round_directive"]
        question = task["question"]
        shards = task["shards"]
        allow_unanswerable_prompt = bool(task.get("allow_unanswerable_prompt", False))
        gold_answerable = bool(task.get("answerable", True))

        # Reserve safe headroom for board + answer turns so vLLM never overflows max_model_len
        board_reserve = min(10240, max(1024, g_agents * (max_msg_tokens + 16)))
        max_shard_tokens = max(1024, max_model_len - board_reserve - (num_rounds * (max_msg_tokens + 64)) - 1024)

        agent_histories: list[list[dict[str, str]]] = []
        shard_truncated_flags: list[bool] = []
        for s in shards:
            shard_txt, was_trunc = _truncate_text_to_tokens(tokenizer, s["text"], max_shard_tokens)
            shard_truncated_flags.append(was_trunc)
            user_turn = (
                f"You are Agent {s['shard_idx']} of {g_agents}.\n"
                f"### PRIVATE CONTEXT SHARD\n{shard_txt}\n\n"
                f"### QUESTION\n{question}\n\n"
                f"### ROUND 1 INSTRUCTION\n{r1_directive}"
            )
            agent_histories.append(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_turn}]
            )

        msg_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_msg_tokens,
            logprobs=10,
        )

        round_messages: list[dict[str, Any]] = []
        round_barriers_ms: list[float] = []
        last_board_text = ""
        last_own_msgs = ["" for _ in range(g_agents)]
        last_prompt_ids: list[list[int] | None] = [None for _ in range(g_agents)]

        for r_idx in range(num_rounds):
            prompts = [
                tokenizer.apply_chat_template(hist, tokenize=False, add_generation_prompt=True)
                for hist in agent_histories
            ]
            t0 = time.perf_counter()
            outputs = llm.generate(prompts, msg_params, use_tqdm=False)
            barrier_ms = (time.perf_counter() - t0) * 1000.0
            round_barriers_ms.append(barrier_ms)

            board_lines: list[str] = []
            for k, req_out in enumerate(outputs):
                raw_text = req_out.outputs[0].text if req_out.outputs else ""
                tel = _extract_vllm_request_telemetry(req_out, prior_prompt_ids=last_prompt_ids[k])
                last_prompt_ids[k] = tel.pop("_prompt_ids")
                silent_p0 = _extract_silent_step0_prob(req_out, tokenizer)
                last_own_msgs[k] = raw_text
                stripped = raw_text.strip()
                is_strict_silent = stripped.lower() in {"<silent/>", "<silent>", "<silent/>.", "<silent>."}
                if not is_strict_silent and stripped:
                    board_lines.append(f"[Agent {k}]: {stripped}")
                round_messages.append(
                    {
                        "round_idx": r_idx,
                        "agent_idx": k,
                        "raw_text": raw_text,
                        "silent_prob_step0": silent_p0,
                        "oracle_has_evidence": bool(shards[k]["oracle_has_evidence"]),
                        "oracle_hop_indices": shards[k].get("oracle_hop_indices", []),
                        "shard_truncated": shard_truncated_flags[k],
                        **tel,
                    }
                )

            raw_board = "\n".join(board_lines) if board_lines else "[Board is empty — no agent posted evidence.]"
            # Guard extreme board overflow if 64 agents all speak max_tokens
            last_board_text, board_was_trunc = _truncate_text_to_tokens(tokenizer, raw_board, board_reserve)

            if r_idx + 1 < num_rounds:
                for k in range(g_agents):
                    agent_histories[k] = [
                        *agent_histories[k],
                        {"role": "assistant", "content": last_own_msgs[k]},
                        {
                            "role": "user",
                            "content": (
                                f"### SHARED BOARD (AFTER ROUND {r_idx + 1})\n{last_board_text}\n\n"
                                f"### ROUND {r_idx + 2} INSTRUCTION\n{followup_directive}"
                            ),
                        },
                    ]

        unans_clause = (
            " If the combined evidence does not support any answer, output `<ANSWER><UNANSWERABLE/></ANSWER>`."
            if allow_unanswerable_prompt
            else ""
        )
        all_g_prompts = []
        for k in range(g_agents):
            ans_hist = [
                *agent_histories[k],
                {"role": "assistant", "content": last_own_msgs[k]},
                {
                    "role": "user",
                    "content": (
                        f"### SHARED BOARD FROM PEERS\n{last_board_text}\n\n"
                        f"### FINAL QUESTION\n{question}\n\n"
                        f"Combine your private shard and the shared board above. "
                        f"Output ONLY the concise final answer wrapped in `<ANSWER>...</ANSWER>` tags.{unans_clause}"
                    ),
                },
            ]
            all_g_prompts.append(tokenizer.apply_chat_template(ans_hist, tokenize=False, add_generation_prompt=True))

        ans_params = SamplingParams(temperature=0.0, max_tokens=128)
        t_ans0 = time.perf_counter()
        all_g_outs = llm.generate(all_g_prompts, ans_params, use_tqdm=False)
        all_g_barrier_ms = (time.perf_counter() - t_ans0) * 1000.0

        all_g_answers = []
        for k, o in enumerate(all_g_outs):
            tel = _extract_vllm_request_telemetry(o, prior_prompt_ids=last_prompt_ids[k])
            tel.pop("_prompt_ids", None)
            all_g_answers.append(
                {
                    "agent_idx": k,
                    "raw_text": o.outputs[0].text if o.outputs else "",
                    **tel,
                }
            )

        one_reader_hist = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"### SHARED BOARD FROM SPECIALIST SHARD AGENTS\n{last_board_text}\n\n"
                    f"### QUESTION\n{question}\n\n"
                    f"Synthesize the verified facts on the board and output ONLY the concise final answer "
                    f"wrapped in `<ANSWER>...</ANSWER>` tags.{unans_clause}"
                ),
            },
        ]
        one_reader_prompt = tokenizer.apply_chat_template(one_reader_hist, tokenize=False, add_generation_prompt=True)
        t_one0 = time.perf_counter()
        one_reader_outs = llm.generate([one_reader_prompt], ans_params, use_tqdm=False)
        one_reader_barrier_ms = (time.perf_counter() - t_one0) * 1000.0
        one_tel = _extract_vllm_request_telemetry(one_reader_outs[0])
        one_tel.pop("_prompt_ids", None)

        rec = {
            "task_id": task_id,
            "task_meta": {
                "task_id": task_id,
                "benchmark": task["benchmark"],
                "tier": task["tier"],
                "item_id": task["item_id"],
                "category": task["category"],
                "policy_name": task["policy_name"],
                "g_agents": g_agents,
                "num_rounds": num_rounds,
                "model_id": model_id,
                "answers_gold": task["answers"],
                "answerable": gold_answerable,
                "allow_unanswerable_prompt": allow_unanswerable_prompt,
                "board_truncated": board_was_trunc,
                "any_shard_truncated": any(shard_truncated_flags),
            },
            "question": question,
            "board_text": last_board_text,
            "round_barriers_ms": round_barriers_ms,
            "messages": round_messages,
            "all_g_barrier_ms": all_g_barrier_ms,
            "all_g_answers": all_g_answers,
            "one_reader_barrier_ms": one_reader_barrier_ms,
            "one_reader_answer": {
                "agent_idx": 0,
                "raw_text": one_reader_outs[0].outputs[0].text if one_reader_outs[0].outputs else "",
                **one_tel,
            },
        }
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if len(sample_records) < return_sample_records:
            sample_records.append(rec)
        completed_this_call += 1

        if completed_this_call % max(1, commit_every) == 0:
            vol.commit()

    vol.commit()
    total_wall = time.perf_counter() - start_wall
    return {
        "completed_this_call": completed_this_call,
        "already_completed_before_call": len(already_done),
        "total_tasks": len(tasks),
        "halted_by_watchdog": halted_by_watchdog,
        "init_seconds": round(init_sec, 2),
        "wall_seconds": round(total_wall, 2),
        "approx_usd": round(total_wall * usd_per_sec, 3),
        "output_vol_path": str(out_path),
        "sample_records": sample_records,
    }


@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=1800,
    volumes={MOUNT_DIR: vol},
)
def run_board_replay_answers(
    payload_relpath: str,
    *,
    model_id: str,
    max_run_usd: float = 0.45,
    usd_per_sec: float = 0.001264,
    max_model_len: int = 32768,
    output_relpath: str = "runs/mve0_gates_raw.jsonl",
) -> dict[str, Any]:
    """Run genuine vLLM Round-2 answers over zero-training gated/routed boards (B2/B3/TopK).

    Because Round-1 shard prefills & step-0 logprobs were already captured in `main`, replaying
    only the gated boards in 1-Reader mode (plus All-G on G<=16) costs pennies while giving
    100% genuine vLLM F1/EM scores for every gate baseline.
    """
    from vllm import LLM, SamplingParams

    start_wall = time.perf_counter()
    max_wall_sec = max(60.0, (max_run_usd / usd_per_sec) * 0.92)
    vol.reload()

    payload_path = Path(MOUNT_DIR) / payload_relpath
    tasks: list[dict[str, Any]] = []
    with payload_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                tasks.append(json.loads(line))

    out_path = Path(MOUNT_DIR) / output_relpath
    out_path.parent.mkdir(parents=True, exist_ok=True)
    already_done = _load_completed_ids(out_path)
    pending = [t for t in tasks if str(t["task_id"]) not in already_done]

    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        enable_prefix_caching=True,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.90,
        trust_remote_code=False,
    )
    tokenizer = llm.get_tokenizer()
    ans_params = SamplingParams(temperature=0.0, max_tokens=64)

    # Batch 1-Reader prompts in chunks of 64 for ultra-fast H100 execution
    completed = 0
    halted_by_watchdog = False
    chunk_size = 64

    for start_i in range(0, len(pending), chunk_size):
        if (time.perf_counter() - start_wall) >= max_wall_sec:
            halted_by_watchdog = True
            break

        chunk = pending[start_i : start_i + chunk_size]
        prompts = []
        for t in chunk:
            board_txt, _ = _truncate_text_to_tokens(tokenizer, t["board_text"], 12000)
            unans_clause = (
                " If the board contains no evidence supporting an answer, output `<ANSWER><UNANSWERABLE/></ANSWER>`."
                if t.get("allow_unanswerable_prompt", False)
                else ""
            )
            hist = [
                {"role": "system", "content": t["system_prompt"]},
                {
                    "role": "user",
                    "content": (
                        f"### SHARED BOARD FROM SPECIALIST SHARD AGENTS\n{board_txt}\n\n"
                        f"### QUESTION\n{t['question']}\n\n"
                        f"Synthesize the verified facts on the board and output ONLY the concise final answer "
                        f"wrapped in `<ANSWER>...</ANSWER>` tags.{unans_clause}"
                    ),
                },
            ]
            prompts.append(tokenizer.apply_chat_template(hist, tokenize=False, add_generation_prompt=True))

        t0 = time.perf_counter()
        outs = llm.generate(prompts, ans_params, use_tqdm=False)
        chunk_ms = (time.perf_counter() - t0) * 1000.0
        per_req_ms = chunk_ms / max(len(chunk), 1)

        with out_path.open("a", encoding="utf-8") as fh:
            for t, o in zip(chunk, outs):
                tel = _extract_vllm_request_telemetry(o)
                tel.pop("_prompt_ids", None)
                rec = {
                    "task_id": t["task_id"],
                    "task_meta": t["task_meta"],
                    "gate_stats": t["gate_stats"],
                    "one_reader_barrier_ms": tel["latency_ms"] if tel["latency_ms"] > 0 else per_req_ms,
                    "one_reader_answer": {
                        "agent_idx": 0,
                        "raw_text": o.outputs[0].text if o.outputs else "",
                        **tel,
                    },
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                completed += 1
        vol.commit()

    total_wall = time.perf_counter() - start_wall
    return {
        "completed_this_call": completed,
        "total_tasks": len(tasks),
        "halted_by_watchdog": halted_by_watchdog,
        "wall_seconds": round(total_wall, 2),
        "approx_usd": round(total_wall * usd_per_sec, 3),
        "output_vol_path": str(out_path),
    }


@app.local_entrypoint()
def entrypoint(
    mode: str = "eval",
    payload_relpath: str = "payloads/smoke.jsonl",
    output_relpath: str = "runs/smoke_raw.jsonl",
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    max_run_usd: float = 0.35,
    max_model_len: int = 32768,
    return_sample_records: int = 2,
    result_local_json: str = "",
) -> None:
    """CLI-callable Modal entrypoint invoked by `qswarm run-mve0`."""
    if mode == "eval":
        res = run_mve_eval_batch.remote(
            payload_relpath,
            model_id=model_id,
            max_run_usd=max_run_usd,
            max_model_len=max_model_len,
            output_relpath=output_relpath,
            return_sample_records=return_sample_records,
        )
    elif mode == "replay":
        res = run_board_replay_answers.remote(
            payload_relpath,
            model_id=model_id,
            max_run_usd=max_run_usd,
            max_model_len=max_model_len,
            output_relpath=output_relpath,
        )
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'eval' or 'replay'.")

    summary_no_samples = {k: v for k, v in res.items() if k != "sample_records"}
    print(json.dumps(summary_no_samples, indent=2))
    if result_local_json:
        Path(result_local_json).parent.mkdir(parents=True, exist_ok=True)
        Path(result_local_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
