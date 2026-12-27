"""Modal H100 training and evaluation engine: co-located vLLM (LoRARequest) + PyTorch PEFT LoRA."""

from __future__ import annotations

import json
import math
import re
import shutil
import string
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

APP_NAME = "quiet-swarm-stage2"
VOLUME_NAME = "quiet-swarm-vol"
MOUNT_DIR = "/vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

train_image = (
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
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)

# ---------------------------------------------------------------------------
# Self-contained deterministic scorers & protocol helpers (identical to quiet_swarm)
# ---------------------------------------------------------------------------
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_PUNCT_TBL = str.maketrans("", "", string.punctuation)
_STRICT_SILENT_RE = re.compile(r"^\s*<\s*silent\s*/?\s*>\s*\.?\s*$", re.IGNORECASE)
_ANSWER_TAG_RE = re.compile(r"<ANSWER>\s*(.*?)\s*</ANSWER>", re.IGNORECASE | re.DOTALL)
_TRUNC_ANS_RE = re.compile(r"<ANSWER>\s*(.+)$", re.IGNORECASE | re.DOTALL)
_UNANS_RE = re.compile(
    r"(<\s*unanswerable\s*/?\s*>|\bunanswerable\b|\bcannot be answered\b|\bno information\b|\bnot mentioned\b)",
    re.IGNORECASE,
)


def _norm_txt(s: str) -> str:
    return _WS_RE.sub(" ", _ARTICLES_RE.sub(" ", s.lower().strip().translate(_PUNCT_TBL))).strip()


def _token_f1(pred: str, gold: str) -> float:
    p = _norm_txt(pred).split()
    g = _norm_txt(gold).split()
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2.0 * pr * rc / (pr + rc)


def _extract_ans(raw: str) -> tuple[str, bool]:
    s = raw.strip()
    if not s:
        return "", False
    m = _ANSWER_TAG_RE.search(s)
    if m:
        ans = m.group(1).strip()
        return ans, bool(ans)
    m2 = _TRUNC_ANS_RE.search(s)
    if m2:
        return m2.group(1).strip(), False
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return (lines[-1] if lines else ""), False


def _score_item(benchmark: str, raw_ans: str, gold: list[str], answerable: bool) -> tuple[float, bool]:
    ext, fmt_ok = _extract_ans(raw_ans)
    if benchmark == "graphwalks":
        cleaned = ext.strip()
        if not cleaned or cleaned.lower() in {"none", "empty", "[]", "{}", "null"}:
            pset = set()
        else:
            ignore = {"nodes", "node", "answer", "final", "the", "are", "is", "and", "none", "parents", "bfs"}
            pset = {t.strip().strip(".:") for t in re.split(r"[\s,;\[\](){}\"']+", cleaned) if t.strip() and t.strip().lower() not in ignore}
        gset = {str(x).strip() for x in gold if str(x).strip()}
        if not gset and not pset:
            return 1.0, fmt_ok
        if not gset or not pset:
            return 0.0, fmt_ok
        inter = len(pset & gset)
        if inter == 0:
            return 0.0, fmt_ok
        pr, rc = inter / len(pset), inter / len(gset)
        return (2.0 * pr * rc / (pr + rc)), fmt_ok

    if not answerable:
        ok = bool(ext.strip().upper() == "<UNANSWERABLE/>" or _UNANS_RE.search(ext))
        return (1.0 if ok else 0.0), fmt_ok
    if not gold:
        return 0.0, fmt_ok
    return max(_token_f1(ext, str(g)) for g in gold), fmt_ok


def _is_strict_silent(text: str) -> bool:
    return bool(_STRICT_SILENT_RE.match(text.strip()))


def _truncate_text(tokenizer: Any, text: str, max_tokens: int) -> tuple[str, bool]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text, False
    half = max(128, max_tokens // 2)
    kept = ids[:half] + ids[-(max_tokens - half) :]
    return tokenizer.decode(kept, skip_special_tokens=True), True


def _build_board_text(msgs: list[str], skip_idx: int | None = None) -> str:
    lines = []
    for k, txt in enumerate(msgs):
        if skip_idx is not None and k == skip_idx:
            continue
        s = txt.strip()
        if s and not _is_strict_silent(s):
            lines.append(f"[Agent {k}]: {s}")
    return "\n".join(lines) if lines else "[Board is empty — no agent posted evidence.]"


def _run_on_gpu_four_mask_linearity_probe(peft_model: Any, vocab_size: int) -> dict[str, Any]:
    """Verify step-0 4-mask gradient additivity on the active PEFT model (math and flash SDP)."""
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    device = next(peft_model.parameters()).device
    torch.manual_seed(17)
    bsz, seqlen = 2, 32
    input_ids = torch.randint(10, min(vocab_size, 5000), (bsz, seqlen), device=device)
    target_ids = torch.randint(10, min(vocab_size, 5000), (bsz, seqlen), device=device)
    adv = torch.randn((bsz, seqlen), device=device, dtype=torch.float32)

    m1 = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
    m2 = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
    m1[:, 6:14] = 1.0
    m2[:, 18:26] = 1.0

    def _grad_for(weights: torch.Tensor, *, force_math_sdp: bool) -> torch.Tensor:
        peft_model.zero_grad(set_to_none=True)
        if force_math_sdp:
            with sdpa_kernel(SDPBackend.MATH):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = peft_model(input_ids=input_ids, use_cache=False)
                lp = F.log_softmax(out.logits.float(), dim=-1)
                tok_lp = lp.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
                loss = -(tok_lp * weights).sum()
                loss.backward()
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = peft_model(input_ids=input_ids, use_cache=False)
            lp = F.log_softmax(out.logits.float(), dim=-1)
            tok_lp = lp.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
            loss = -(tok_lp * weights).sum()
            loss.backward()
        grads = [p.grad.detach().float().reshape(-1) for p in peft_model.parameters() if p.requires_grad and p.grad is not None]
        return torch.cat(grads)

    peft_model.train()
    # 1. Deterministic Math-SDP check (additive + weighted)
    mg1 = _grad_for(m1 * adv, force_math_sdp=True)
    mg2 = _grad_for(m2 * adv, force_math_sdp=True)
    mg3 = _grad_for((m1 + m2) * adv, force_math_sdp=True)
    mg4 = _grad_for((2.0 * m1 + 0.5 * m2) * adv, force_math_sdp=True)
    math_norm3 = float(mg3.norm().item())
    math_norm4 = float(mg4.norm().item())
    math_add_err = float(((mg1 + mg2) - mg3).norm().item() / max(math_norm3, 1e-12))
    math_wgt_err = float(((2.0 * mg1 + 0.5 * mg2) - mg4).norm().item() / max(math_norm4, 1e-12))

    # 2. Production H100 Flash-SDP 4-disjoint-mask sum check
    ma = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
    mb = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
    mc = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
    md = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
    ma[:, 2:8] = 1.0
    mb[:, 9:15] = 1.0
    mc[:, 16:22] = 1.0
    md[:, 23:29] = 1.0
    ga = _grad_for(ma * adv, force_math_sdp=False)
    gb = _grad_for(mb * adv, force_math_sdp=False)
    gc = _grad_for(mc * adv, force_math_sdp=False)
    gd = _grad_for(md * adv, force_math_sdp=False)
    gunion = _grad_for((ma + mb + mc + md) * adv, force_math_sdp=False)
    peft_model.zero_grad(set_to_none=True)

    flash_norm = float(gunion.norm().item())
    flash_4m_err = float(((ga + gb + gc + gd) - gunion).norm().item() / max(flash_norm, 1e-12))

    passed = (math_add_err < 0.02) and (math_wgt_err < 0.02) and (flash_4m_err < 0.025) and (math_norm3 > 0.0)
    return {
        "passed": passed,
        "math_additive_rel_error": math_add_err,
        "math_weighted_rel_error": math_wgt_err,
        "flash_4mask_additive_rel_error": flash_4m_err,
        "math_threshold": 0.02,
        "flash_threshold": 0.025,
        "grad_norm_union": math_norm3,
    }


def _safe_std(x: Any, dim: int = 0, eps: float = 1e-6) -> Any:
    import torch

    mean = x.mean(dim=dim, keepdim=True)
    c = x - mean
    std = c.pow(2).mean(dim=dim, keepdim=True).sqrt()
    zv = std <= eps
    out = c / torch.where(zv, torch.ones_like(std), std + eps)
    return torch.where(zv, torch.zeros_like(out), out)


def _compute_method_advantages(
    method: str,
    rewards: Any,  # (N, G)
    board_tokens: Any,  # (N, G)
    replay_delta: Any | None,  # (N, G) exact r(B) - r(B \ {m_k}) for AODR
    replay_resolved: Any | None = None,  # (N, G) bool: (r(B) > 0.02) | (r(B \ {m_k}) > 0.02)
    *,
    max_msg_tokens: float = 96.0,
) -> tuple[Any, Any]:
    """Compute span-separated (ans_adv, msg_adv) matching quiet_swarm.credit.estimators."""
    import torch

    n_roll, g = rewards.shape
    a_self = _safe_std(rewards, dim=0)
    r_peer = (rewards.sum(dim=1, keepdim=True) - rewards) / float(max(1, g - 1))
    a_cmr = _safe_std(r_peer - r_peer.mean(dim=0, keepdim=True), dim=0)
    norm_len = (board_tokens.float() / max(max_msg_tokens, 1.0)).clamp(min=0.0, max=2.0)

    if method == "B1_rl_como_loo":
        return a_self, a_self + a_cmr

    if method == "B2_rl_flat_tax":
        return a_self, (a_self + a_cmr) - 0.30 * norm_len

    if method == "C_rl_aodr":
        silent_mask = board_tokens <= 0
        delta = torch.zeros_like(rewards) if replay_delta is None else torch.where(silent_mask, torch.zeros_like(rewards), replay_delta)
        base_ext = torch.where(silent_mask, torch.zeros_like(norm_len), 0.04 + 0.14 * norm_len)
        # Unobserved-Counterfactual Attenuation (UCA): when both r(B) and r(B\{m_k}) <= 0.02,
        # scale externality by 0.25x so intermediate Hop-1 evidence isn't crushed before Hop-2 speaks.
        if replay_resolved is not None:
            raw_ext = torch.where(replay_resolved, base_ext, 0.25 * base_ext)
        else:
            raw_ext = base_ext
        # Congestion-protected positive-lift cap (prevents Step-0 evidence suppression)
        pos_lift = (~silent_mask) & (delta > 0.04)
        ext_cost = torch.where(pos_lift, torch.minimum(raw_ext, 0.5 * delta), raw_ext)
        net_u = delta - ext_cost
        rms = net_u.pow(2).mean().sqrt().clamp(min=0.05)
        msg_adv = (net_u / rms) + 0.20 * a_self
        return a_self, msg_adv

    if method == "C2_rl_aodr_v2":
        silent_mask = board_tokens <= 0
        delta = torch.zeros_like(rewards) if replay_delta is None else torch.where(silent_mask, torch.zeros_like(rewards), replay_delta)
        resolved = torch.ones_like(rewards, dtype=torch.bool) if replay_resolved is None else replay_resolved
        chatter_mask = (~silent_mask) & (resolved | (delta < -0.02)) & (delta <= 0.02)
        chatter_tax = torch.where(chatter_mask, 0.12 + 0.38 * norm_len, torch.zeros_like(norm_len))
        msg_adv = ((a_self + a_cmr) + 1.5 * delta - chatter_tax).clamp(-3.0, 3.0)
        return a_self, msg_adv

    raise ValueError(f"Unknown RL method '{method}'")


def _compute_batched_span_logprobs(
    peft_model: Any,
    batch_items: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    *,
    with_grad: bool,
    use_ref: bool = False,
) -> list[Any]:
    """Compute fp32 per-token log-probabilities over each item's generated span in a single padded batch."""
    import torch
    import torch.nn.functional as F

    device = next(peft_model.parameters()).device
    full_seqs = [p + g for p, g in batch_items]
    max_len = max(len(s) for s in full_seqs)
    bsz = len(full_seqs)

    inp_mat = torch.full((bsz, max_len - 1), pad_token_id, dtype=torch.long, device=device)
    tgt_mat = torch.full((bsz, max_len - 1), pad_token_id, dtype=torch.long, device=device)
    attn_mat = torch.zeros((bsz, max_len - 1), dtype=torch.long, device=device)

    spans: list[tuple[int, int]] = []
    for i, ((p_ids, g_ids), seq) in enumerate(zip(batch_items, full_seqs)):
        l_in = len(seq) - 1
        inp_mat[i, :l_in] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
        tgt_mat[i, :l_in] = torch.tensor(seq[1:], dtype=torch.long, device=device)
        attn_mat[i, :l_in] = 1
        spans.append((max(0, len(p_ids) - 1), len(g_ids)))

    ctx_grad = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx_grad:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if use_ref:
                with peft_model.disable_adapter():
                    logits = peft_model(input_ids=inp_mat, attention_mask=attn_mat, use_cache=False).logits
            else:
                logits = peft_model(input_ids=inp_mat, attention_mask=attn_mat, use_cache=False).logits

        out_lps: list[Any] = []
        for i, (st, gl) in enumerate(spans):
            span_logits = logits[i, st : st + gl, :].float()
            span_tgt = tgt_mat[i, st : st + gl]
            lp = F.log_softmax(span_logits, dim=-1)
            tok_lp = lp.gather(dim=-1, index=span_tgt.unsqueeze(-1)).squeeze(-1)
            out_lps.append(tok_lp)
    return out_lps


@app.function(
    image=train_image,
    gpu="H100",
    timeout=3600,
    volumes={MOUNT_DIR: vol},
)
def run_stage2_posttrain(
    train_payload_relpath: str,
    *,
    method: str,  # D_sft_distill | B1_rl_como_loo | B2_rl_flat_tax | C_rl_aodr
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    model_slug: str = "qwen25_7b",
    num_steps: int = 60,
    batch_queries: int = 4,
    n_rollouts: int = 4,
    lr: float = 2e-5,
    kl_beta: float = 0.02,
    clip_eps: float = 0.2,
    max_run_usd: float = 1.50,
    usd_per_sec: float = 0.001264,
    seed: int = 42,
    save_name: str = "",
) -> dict[str, Any]:
    """Run co-located vLLM + PEFT LoRA post-training with a step-0 gradient linearity check."""
    import numpy as np
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    start_wall = time.perf_counter()
    max_wall_sec = max(120.0, (max_run_usd / usd_per_sec) * 0.92)
    np.random.seed(seed)
    vol.reload()

    payload_path = Path(MOUNT_DIR) / train_payload_relpath
    train_queries: list[dict[str, Any]] = [
        json.loads(ln) for ln in payload_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]

    # Initialize vLLM before touching torch.cuda in the parent process to avoid spawn conflicts.
    t_init0 = time.perf_counter()
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        enable_prefix_caching=True,
        enable_lora=True,
        max_lora_rank=16,
        max_loras=2,
        max_model_len=16384,
        gpu_memory_utilization=0.45,
        trust_remote_code=False,
    )
    tokenizer = llm.get_tokenizer()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=False,
    )
    base_model.config.use_cache = False
    base_model.enable_input_require_grads()
    base_model.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg, autocast_adapter_dtype=True)
    # Keep trainable LoRA weights in fp32 to prevent bf16 mantissa truncation on small lr updates.
    for p in peft_model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = True
    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.0,
    )
    init_sec = time.perf_counter() - t_init0

    preflight = _run_on_gpu_four_mask_linearity_probe(peft_model, vocab_size=len(tokenizer))
    if not preflight["passed"]:
        raise RuntimeError(f"Step-0 on-GPU 4-mask gradient linearity failed: {preflight}")

    adapter_label = save_name or method
    out_dir = Path(MOUNT_DIR) / "stage2" / "adapters" / model_slug / adapter_label
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_path = out_dir / "train_curve.jsonl"
    if curve_path.exists():
        curve_path.unlink()

    tmp_lora_root = Path(f"/tmp/qswarm_lora_{model_slug}_{method}")
    if tmp_lora_root.exists():
        shutil.rmtree(tmp_lora_root)
    tmp_lora_root.mkdir(parents=True, exist_ok=True)

    # Save initial step-0 adapter so vLLM uses LoRARequest consistently from step 0
    curr_lora_dir = tmp_lora_root / "step_0"
    peft_model.save_pretrained(str(curr_lora_dir))
    lora_req = LoRARequest(f"{method}_s0", 1, str(curr_lora_dir))

    msg_params = SamplingParams(temperature=0.90, top_p=0.95, max_tokens=96, logprobs=1)
    ans_params = SamplingParams(temperature=0.2, top_p=0.95, max_tokens=96, logprobs=1)
    greedy_replay_params = SamplingParams(temperature=0.0, max_tokens=96)

    steps_completed = 0
    halted_by_watchdog = False
    curve_rows: list[dict[str, Any]] = []

    for step in range(num_steps):
        if (time.perf_counter() - start_wall) >= max_wall_sec:
            halted_by_watchdog = True
            break

        t_step0 = time.perf_counter()
        batch_qs = [
            train_queries[(step * batch_queries + j) % len(train_queries)]
            for j in range(batch_queries)
        ]

        # ---- Phase A: Batched Round-1 Message Rollouts (batch_queries * N * G) ----
        r1_prompts: list[str] = []
        r1_meta: list[tuple[int, int, int]] = []  # (q_idx, roll_idx, agent_idx)
        r1_histories: dict[tuple[int, int, int], list[dict[str, str]]] = {}

        for qi, q in enumerate(batch_qs):
            g_agents = len(q["shards"])
            sys_p = q["system_prompt"]
            r1_dir = q["round1_directive"]
            for ni in range(n_rollouts):
                for s in q["shards"]:
                    k = int(s["shard_idx"])
                    shard_txt, _ = _truncate_text(tokenizer, s["text"], 2800)
                    hist = [
                        {"role": "system", "content": sys_p},
                        {
                            "role": "user",
                            "content": (
                                f"You are Agent {k} of {g_agents}.\n"
                                f"### PRIVATE CONTEXT SHARD\n{shard_txt}\n\n"
                                f"### QUESTION\n{q['question']}\n\n"
                                f"### ROUND 1 INSTRUCTION\n{r1_dir}"
                            ),
                        },
                    ]
                    r1_histories[(qi, ni, k)] = hist
                    r1_prompts.append(tokenizer.apply_chat_template(hist, tokenize=False, add_generation_prompt=True))
                    r1_meta.append((qi, ni, k))

        r1_outs = llm.generate(r1_prompts, msg_params, lora_request=lora_req, use_tqdm=False)

        # Store R1 emissions & build compact boards
        r1_data: dict[tuple[int, int, int], dict[str, Any]] = {}
        for (qi, ni, k), out in zip(r1_meta, r1_outs):
            seq = out.outputs[0]
            raw_txt = seq.text
            gen_ids = list(seq.token_ids)
            old_lps = []
            for tid, lp_dict in zip(gen_ids, seq.logprobs or []):
                old_lps.append(float(lp_dict[tid].logprob) if (lp_dict and tid in lp_dict) else -1.0)
            is_sil = _is_strict_silent(raw_txt)
            r1_data[(qi, ni, k)] = {
                "prompt_ids": list(out.prompt_token_ids),
                "gen_ids": gen_ids,
                "old_lps": old_lps,
                "raw_text": raw_txt,
                "is_silent": is_sil,
                "board_tokens": 0 if is_sil else max(1, len(gen_ids)),
                "oracle_has_evidence": bool(batch_qs[qi]["shards"][k]["oracle_has_evidence"]),
            }

        boards: dict[tuple[int, int], str] = {}
        for qi, q in enumerate(batch_qs):
            g_agents = len(q["shards"])
            for ni in range(n_rollouts):
                msgs_list = [r1_data[(qi, ni, k)]["raw_text"] for k in range(g_agents)]
                boards[(qi, ni)] = _build_board_text(msgs_list)

        # ---- Phase B: Batched Round-2 All-G Answers ----
        r2_prompts: list[str] = []
        r2_meta: list[tuple[int, int, int]] = []
        for qi, q in enumerate(batch_qs):
            g_agents = len(q["shards"])
            for ni in range(n_rollouts):
                b_txt = boards[(qi, ni)]
                for k in range(g_agents):
                    ans_hist = [
                        *r1_histories[(qi, ni, k)],
                        {"role": "assistant", "content": r1_data[(qi, ni, k)]["raw_text"]},
                        {
                            "role": "user",
                            "content": (
                                f"### SHARED BOARD FROM PEERS\n{b_txt}\n\n"
                                f"### FINAL QUESTION\n{q['question']}\n\n"
                                f"Combine your private shard and the shared board above. "
                                f"Output ONLY the concise final answer wrapped in <ANSWER>...</ANSWER> tags."
                            ),
                        },
                    ]
                    r2_prompts.append(tokenizer.apply_chat_template(ans_hist, tokenize=False, add_generation_prompt=True))
                    r2_meta.append((qi, ni, k))

        r2_outs = llm.generate(r2_prompts, ans_params, lora_request=lora_req, use_tqdm=False)

        r2_data: dict[tuple[int, int, int], dict[str, Any]] = {}
        for (qi, ni, k), out in zip(r2_meta, r2_outs):
            seq = out.outputs[0]
            raw_ans = seq.text
            gen_ids = list(seq.token_ids)
            old_lps = []
            for tid, lp_dict in zip(gen_ids, seq.logprobs or []):
                old_lps.append(float(lp_dict[tid].logprob) if (lp_dict and tid in lp_dict) else -1.0)
            q = batch_qs[qi]
            rew, fmt_ok = _score_item(q["benchmark"], raw_ans, q["answers"], bool(q.get("answerable", True)))
            r2_data[(qi, ni, k)] = {
                "prompt_ids": list(out.prompt_token_ids),
                "gen_ids": gen_ids,
                "old_lps": old_lps,
                "raw_text": raw_ans,
                "reward": float(rew),
                "format_ok": bool(fmt_ok),
            }

        # ---- Phase C (AODR ONLY): Batched Exact Greedy Active-Only Leave-One-Out Board Replays ----
        aodr_deltas: dict[int, torch.Tensor] = {}
        aodr_resolved: dict[int, torch.Tensor] = {}
        active_replay_count = 0
        total_agent_slots = 0
        resolved_active_count = 0
        pos_delta_count = 0
        if method in {"C_rl_aodr", "C2_rl_aodr_v2"}:
            replay_prompts: list[str] = []
            replay_keys: list[tuple[int, int, int | None]] = []  # (qi, ni, skip_k or None for full board)

            for qi, q in enumerate(batch_qs):
                g_agents = len(q["shards"])
                for ni in range(n_rollouts):
                    msgs_list = [r1_data[(qi, ni, k)]["raw_text"] for k in range(g_agents)]
                    active_ks = [k for k in range(g_agents) if r1_data[(qi, ni, k)]["board_tokens"] > 0]
                    total_agent_slots += g_agents
                    if not active_ks:
                        continue
                    # Full board greedy baseline r(B)
                    for skip_k in [None, *active_ks]:
                        b_sub = _build_board_text(msgs_list, skip_idx=skip_k)
                        hist_r = [
                            {"role": "system", "content": q["system_prompt"]},
                            {
                                "role": "user",
                                "content": (
                                    f"### SHARED BOARD FROM SPECIALIST SHARD AGENTS\n{b_sub}\n\n"
                                    f"### QUESTION\n{q['question']}\n\n"
                                    f"Synthesize the verified facts on the board and output ONLY the concise "
                                    f"final answer wrapped in <ANSWER>...</ANSWER> tags."
                                ),
                            },
                        ]
                        replay_prompts.append(
                            tokenizer.apply_chat_template(hist_r, tokenize=False, add_generation_prompt=True)
                        )
                        replay_keys.append((qi, ni, skip_k))
                    active_replay_count += len(active_ks)

            replay_scores: dict[tuple[int, int, int | None], float] = {}
            if replay_prompts:
                rep_outs = llm.generate(replay_prompts, greedy_replay_params, lora_request=lora_req, use_tqdm=False)
                for key, out in zip(replay_keys, rep_outs):
                    qi = key[0]
                    q = batch_qs[qi]
                    sc, _ = _score_item(q["benchmark"], out.outputs[0].text, q["answers"], bool(q.get("answerable", True)))
                    replay_scores[key] = float(sc)

            for qi, q in enumerate(batch_qs):
                g_agents = len(q["shards"])
                d_mat = torch.zeros((n_rollouts, g_agents), dtype=torch.float32)
                res_mat = torch.zeros((n_rollouts, g_agents), dtype=torch.bool)
                for ni in range(n_rollouts):
                    full_sc = replay_scores.get((qi, ni, None), 0.0)
                    for k in range(g_agents):
                        if r1_data[(qi, ni, k)]["board_tokens"] > 0:
                            without_sc = replay_scores.get((qi, ni, k), full_sc)
                            d_val = full_sc - without_sc
                            d_mat[ni, k] = d_val
                            is_res = (full_sc > 0.02) or (without_sc > 0.02)
                            res_mat[ni, k] = is_res
                            if is_res:
                                resolved_active_count += 1
                            if d_val > 0.02:
                                pos_delta_count += 1
                aodr_deltas[qi] = d_mat
                aodr_resolved[qi] = res_mat

        # ---- Phase D: Compute Span Advantages / SFT Targets & Run fp32-Logprob LoRA Update ----
        peft_model.train()
        optimizer.zero_grad(set_to_none=True)

        # Collect training examples: (prompt_ids, gen_ids, old_lps, advantage_or_none_for_sft)
        train_spans: list[tuple[list[int], list[int], list[float], float]] = []
        for qi, q in enumerate(batch_qs):
            g_agents = len(q["shards"])
            rew_mat = torch.tensor(
                [[r2_data[(qi, ni, k)]["reward"] for k in range(g_agents)] for ni in range(n_rollouts)],
                dtype=torch.float32,
            )
            btok_mat = torch.tensor(
                [[r1_data[(qi, ni, k)]["board_tokens"] for k in range(g_agents)] for ni in range(n_rollouts)],
                dtype=torch.float32,
            )

            if method == "D_sft_distill":
                # Recipe-matched Rejection-Sampling SFT: pick best rollout per query (tie-break by concise board!)
                roll_means = rew_mat.mean(dim=1)
                roll_btok_norm = btok_mat.sum(dim=1) / float(max(1, g_agents * 96))
                best_n = int(torch.argmax(roll_means - 0.01 * roll_btok_norm).item())
                if float(roll_means[best_n].item()) > 0.0:
                    for k in range(g_agents):
                        if r1_data[(qi, best_n, k)]["gen_ids"]:
                            train_spans.append((r1_data[(qi, best_n, k)]["prompt_ids"], r1_data[(qi, best_n, k)]["gen_ids"], r1_data[(qi, best_n, k)]["old_lps"], 1.0))
                        if r2_data[(qi, best_n, k)]["reward"] > 0.0 and r2_data[(qi, best_n, k)]["gen_ids"]:
                            train_spans.append((r2_data[(qi, best_n, k)]["prompt_ids"], r2_data[(qi, best_n, k)]["gen_ids"], r2_data[(qi, best_n, k)]["old_lps"], 1.0))
            else:
                ans_adv, msg_adv = _compute_method_advantages(
                    method,
                    rew_mat,
                    btok_mat,
                    aodr_deltas.get(qi),
                    aodr_resolved.get(qi),
                    max_msg_tokens=96.0,
                )
                for ni in range(n_rollouts):
                    for k in range(g_agents):
                        m_a = float(msg_adv[ni, k].item())
                        a_a = float(ans_adv[ni, k].item())
                        if abs(m_a) > 1e-5 and r1_data[(qi, ni, k)]["gen_ids"]:
                            train_spans.append((r1_data[(qi, ni, k)]["prompt_ids"], r1_data[(qi, ni, k)]["gen_ids"], r1_data[(qi, ni, k)]["old_lps"], m_a))
                        if abs(a_a) > 1e-5 and r2_data[(qi, ni, k)]["gen_ids"]:
                            train_spans.append((r2_data[(qi, ni, k)]["prompt_ids"], r2_data[(qi, ni, k)]["gen_ids"], r2_data[(qi, ni, k)]["old_lps"], a_a))

        # Unbiased uniform random subsample of 48 spans sorted by length for fast micro_bsz=12 backward
        valid_spans = [sp for sp in train_spans if sp[1] and (len(sp[0]) + len(sp[1]) <= 4096)]
        if len(valid_spans) > 48:
            idxs = np.random.choice(len(valid_spans), size=48, replace=False)
            valid_spans = [valid_spans[i] for i in idxs]
        valid_spans.sort(key=lambda sp: len(sp[0]) + len(sp[1]))

        total_loss_val = 0.0
        total_kl_val = 0.0
        engine_kl_vals: list[float] = []
        clip_fracs: list[float] = []
        n_spans = max(1, len(valid_spans))
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
        micro_bsz = 12

        for mb_start in range(0, len(valid_spans), micro_bsz):
            mb = valid_spans[mb_start : mb_start + micro_bsz]
            mb_pairs = [(p_ids, g_ids) for p_ids, g_ids, _, _ in mb]
            curr_lps = _compute_batched_span_logprobs(
                peft_model, mb_pairs, pad_id, with_grad=True, use_ref=False
            )
            if method == "D_sft_distill":
                mb_loss = sum((-lp.mean() for lp in curr_lps)) / float(n_spans)
                mb_loss.backward()
                total_loss_val += float(mb_loss.item())
            else:
                ref_lps = _compute_batched_span_logprobs(
                    peft_model, mb_pairs, pad_id, with_grad=False, use_ref=True
                )
                mb_loss_terms = []
                mb_kl_sum = 0.0
                for (_, g_ids, old_lps, adv_val), curr_lp, ref_lp in zip(mb, curr_lps, ref_lps):
                    old_lp_t = torch.tensor(old_lps[: len(g_ids)], dtype=torch.float32, device=curr_lp.device)
                    log_ratio = (curr_lp - old_lp_t).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    adv_t = torch.tensor(adv_val, dtype=torch.float32, device=curr_lp.device)
                    pg_loss = -torch.minimum(ratio * adv_t, clipped * adv_t).mean()

                    ref_lr = (ref_lp - curr_lp).clamp(-10.0, 10.0)
                    kl_loss = ((torch.exp(ref_lr) - 1.0) - ref_lr).mean()
                    mb_loss_terms.append(pg_loss + kl_beta * kl_loss)
                    mb_kl_sum += float(kl_loss.item())
                    with torch.no_grad():
                        eng_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                        c_frac = float(((ratio > 1.0 + clip_eps) | (ratio < 1.0 - clip_eps)).float().mean().item())
                        engine_kl_vals.append(eng_kl)
                        clip_fracs.append(c_frac)
                mb_loss = sum(mb_loss_terms) / float(n_spans)
                mb_loss.backward()
                total_loss_val += float(mb_loss.item())
                total_kl_val += mb_kl_sum / float(n_spans)

        grad_norm = 0.0
        if valid_spans:
            grad_norm = float(torch.nn.utils.clip_grad_norm_([p for p in peft_model.parameters() if p.requires_grad], 1.0).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            # Pristine-base LoRA adapter handoff to vLLM (ZERO incremental bf16 merge!)
            next_lora_dir = tmp_lora_root / f"step_{step + 1}"
            peft_model.save_pretrained(str(next_lora_dir))
            lora_req = LoRARequest(f"{method}_s{step + 1}", step + 2, str(next_lora_dir))
            old_dir = tmp_lora_root / f"step_{step - 1}"
            if step >= 1 and old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)

        # ---- Phase E: Honest Diagnostics (Format-Pass vs Solved|Format, TSR/FSR post-hoc only!) ----
        all_r = [v["reward"] for v in r2_data.values()]
        all_fmt = [float(v["format_ok"]) for v in r2_data.values()]
        solved_fmt = [v["reward"] for v in r2_data.values() if v["format_ok"]]
        ev_msgs = [v for v in r1_data.values() if v["oracle_has_evidence"]]
        non_ev_msgs = [v for v in r1_data.values() if not v["oracle_has_evidence"]]
        tsr = sum(1 for v in non_ev_msgs if v["is_silent"]) / max(1, len(non_ev_msgs))
        fsr = sum(1 for v in ev_msgs if v["is_silent"]) / max(1, len(ev_msgs))
        mean_btok = float(np.mean([sum(r1_data[(qi, ni, k)]["board_tokens"] for k in range(len(batch_qs[qi]["shards"]))) for qi in range(len(batch_qs)) for ni in range(n_rollouts)]))

        row = {
            "step": step,
            "method": method,
            "step_sec": round(time.perf_counter() - t_step0, 2),
            "n_spans": len(valid_spans),
            "n_candidate_spans": len(train_spans),
            "loss": round(total_loss_val, 5),
            "kl_ref": round(total_kl_val, 5),
            "engine_kl": round(float(np.mean(engine_kl_vals)), 5) if engine_kl_vals else 0.0,
            "clip_fraction": round(float(np.mean(clip_fracs)), 4) if clip_fracs else 0.0,
            "grad_norm": round(grad_norm, 4),
            "mean_reward": round(float(np.mean(all_r)), 4),
            "format_pass_rate": round(float(np.mean(all_fmt)), 4),
            "solved_given_format": round(float(np.mean(solved_fmt)), 4) if solved_fmt else 0.0,
            "true_silence_rate": round(tsr, 4),
            "false_silence_rate": round(fsr, 4),
            "mean_board_tokens": round(mean_btok, 1),
            "active_replay_fraction": round(active_replay_count / max(1, total_agent_slots), 4) if method in {"C_rl_aodr", "C2_rl_aodr_v2"} else 0.0,
            "resolved_active_fraction": round(resolved_active_count / max(1, active_replay_count), 4) if method in {"C_rl_aodr", "C2_rl_aodr_v2"} else 0.0,
            "pos_delta_active_fraction": round(pos_delta_count / max(1, active_replay_count), 4) if method in {"C_rl_aodr", "C2_rl_aodr_v2"} else 0.0,
        }
        curve_rows.append(row)
        with curve_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        steps_completed += 1

        if steps_completed % 15 == 0:
            peft_model.save_pretrained(str(out_dir))
            vol.commit()

    # Final save & commit
    peft_model.save_pretrained(str(out_dir))
    total_wall = time.perf_counter() - start_wall
    summary = {
        "method": method,
        "model_id": model_id,
        "model_slug": model_slug,
        "steps_completed": steps_completed,
        "target_steps": num_steps,
        "halted_by_watchdog": halted_by_watchdog,
        "init_seconds": round(init_sec, 2),
        "wall_seconds": round(total_wall, 2),
        "approx_usd": round(total_wall * usd_per_sec, 3),
        "preflight_four_mask_linearity": preflight,
        "adapter_vol_dir": str(out_dir),
        "final_step_metrics": curve_rows[-1] if curve_rows else {},
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    return summary


@app.function(
    image=train_image,
    gpu="H100",
    timeout=5400,
    volumes={MOUNT_DIR: vol},
)
def run_stage2_train_suite(
    train_payload_relpath: str,
    *,
    methods: tuple[str, ...] = ("D_sft_distill", "B1_rl_como_loo", "B2_rl_flat_tax", "C_rl_aodr"),
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    model_slug: str = "qwen25_7b",
    num_steps: int = 48,
    batch_queries: int = 4,
    n_rollouts: int = 4,
    lr: float = 2e-5,
    kl_beta: float = 0.02,
    clip_eps: float = 0.2,
    max_run_usd: float = 3.60,
    usd_per_sec: float = 0.001264,
    seed: int = 42,
) -> dict[str, Any]:
    """Boot vLLM + PEFT ONCE and train all 4 methods from bitwise-identical Step-0 LoRA weights."""
    import numpy as np
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    start_wall = time.perf_counter()
    max_wall_sec = max(180.0, (max_run_usd / usd_per_sec) * 0.92)
    vol.reload()

    payload_path = Path(MOUNT_DIR) / train_payload_relpath
    train_queries: list[dict[str, Any]] = [
        json.loads(ln) for ln in payload_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]

    t_init0 = time.perf_counter()
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        enable_prefix_caching=True,
        enable_lora=True,
        max_lora_rank=16,
        max_loras=4,
        max_model_len=16384,
        gpu_memory_utilization=0.45,
        trust_remote_code=False,
    )
    tokenizer = llm.get_tokenizer()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=False,
    )
    base_model.config.use_cache = False
    base_model.enable_input_require_grads()
    base_model.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg, autocast_adapter_dtype=True)
    for p in peft_model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = True
    init_sec = time.perf_counter() - t_init0

    preflight = _run_on_gpu_four_mask_linearity_probe(peft_model, vocab_size=len(tokenizer))
    if not preflight["passed"]:
        raise RuntimeError(f"Step-0 on-GPU 4-Mask Gradient Linearity FAILED: {preflight}")

    # Snapshot bitwise-identical Step-0 fp32 LoRA weights for exact apples-to-apples reset across methods
    init_lora_state = {
        name: p.detach().cpu().clone()
        for name, p in peft_model.named_parameters()
        if p.requires_grad
    }

    msg_params = SamplingParams(temperature=0.90, top_p=0.95, max_tokens=96, logprobs=1)
    ans_params = SamplingParams(temperature=0.2, top_p=0.95, max_tokens=96, logprobs=1)
    greedy_replay_params = SamplingParams(temperature=0.0, max_tokens=96)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    suite_runs: list[dict[str, Any]] = []
    suite_halted = False

    for m_idx, method in enumerate(methods):
        if (time.perf_counter() - start_wall) >= max_wall_sec:
            suite_halted = True
            break

        m_t0 = time.perf_counter()
        # Restore exact Step-0 LoRA weights, RNG seeds, and fresh AdamW
        for name, p in peft_model.named_parameters():
            if p.requires_grad:
                p.data.copy_(init_lora_state[name].to(p.device))
        torch.manual_seed(seed)
        np.random.seed(seed)
        optimizer = torch.optim.AdamW(
            [p for p in peft_model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0.0,
        )

        out_dir = Path(MOUNT_DIR) / "stage2" / "adapters" / model_slug / method
        out_dir.mkdir(parents=True, exist_ok=True)
        curve_path = out_dir / "train_curve.jsonl"
        if curve_path.exists():
            curve_path.unlink()

        tmp_lora_root = Path(f"/tmp/qswarm_suite_{model_slug}_{method}")
        if tmp_lora_root.exists():
            shutil.rmtree(tmp_lora_root)
        tmp_lora_root.mkdir(parents=True, exist_ok=True)

        lora_id_base = (m_idx + 1) * 1000
        curr_lora_dir = tmp_lora_root / "step_0"
        peft_model.save_pretrained(str(curr_lora_dir))
        lora_req = LoRARequest(f"{method}_s0", lora_id_base, str(curr_lora_dir))

        steps_done = 0
        m_halted = False
        curve_rows: list[dict[str, Any]] = []

        for step in range(num_steps):
            if (time.perf_counter() - start_wall) >= max_wall_sec:
                m_halted = True
                suite_halted = True
                break

            t_step0 = time.perf_counter()
            batch_qs = [train_queries[(step * batch_queries + j) % len(train_queries)] for j in range(batch_queries)]

            # Phase A: Batched Round-1 rollouts
            r1_prompts: list[str] = []
            r1_meta: list[tuple[int, int, int]] = []
            r1_histories: dict[tuple[int, int, int], list[dict[str, str]]] = {}
            for qi, q in enumerate(batch_qs):
                g_agents = len(q["shards"])
                for ni in range(n_rollouts):
                    for s in q["shards"]:
                        k = int(s["shard_idx"])
                        shard_txt, _ = _truncate_text(tokenizer, s["text"], 2800)
                        hist = [
                            {"role": "system", "content": q["system_prompt"]},
                            {
                                "role": "user",
                                "content": (
                                    f"You are Agent {k} of {g_agents}.\n"
                                    f"### PRIVATE CONTEXT SHARD\n{shard_txt}\n\n"
                                    f"### QUESTION\n{q['question']}\n\n"
                                    f"### ROUND 1 INSTRUCTION\n{q['round1_directive']}"
                                ),
                            },
                        ]
                        r1_histories[(qi, ni, k)] = hist
                        r1_prompts.append(tokenizer.apply_chat_template(hist, tokenize=False, add_generation_prompt=True))
                        r1_meta.append((qi, ni, k))

            r1_outs = llm.generate(r1_prompts, msg_params, lora_request=lora_req, use_tqdm=False)
            r1_data: dict[tuple[int, int, int], dict[str, Any]] = {}
            for (qi, ni, k), out in zip(r1_meta, r1_outs):
                seq = out.outputs[0]
                raw_txt = seq.text
                gen_ids = list(seq.token_ids)
                old_lps = [float(d[tid].logprob) if (d and tid in d) else -1.0 for tid, d in zip(gen_ids, seq.logprobs or [])]
                is_sil = _is_strict_silent(raw_txt)
                r1_data[(qi, ni, k)] = {
                    "prompt_ids": list(out.prompt_token_ids),
                    "gen_ids": gen_ids,
                    "old_lps": old_lps,
                    "raw_text": raw_txt,
                    "is_silent": is_sil,
                    "board_tokens": 0 if is_sil else max(1, len(gen_ids)),
                    "oracle_has_evidence": bool(batch_qs[qi]["shards"][k]["oracle_has_evidence"]),
                }

            boards = {
                (qi, ni): _build_board_text([r1_data[(qi, ni, k)]["raw_text"] for k in range(len(q["shards"]))])
                for qi, q in enumerate(batch_qs)
                for ni in range(n_rollouts)
            }

            # Phase B: Batched Round-2 All-G answers
            r2_prompts: list[str] = []
            r2_meta: list[tuple[int, int, int]] = []
            for qi, q in enumerate(batch_qs):
                for ni in range(n_rollouts):
                    b_txt = boards[(qi, ni)]
                    for k in range(len(q["shards"])):
                        ans_hist = [
                            *r1_histories[(qi, ni, k)],
                            {"role": "assistant", "content": r1_data[(qi, ni, k)]["raw_text"]},
                            {
                                "role": "user",
                                "content": (
                                    f"### SHARED BOARD FROM PEERS\n{b_txt}\n\n"
                                    f"### FINAL QUESTION\n{q['question']}\n\n"
                                    f"Combine your private shard and the shared board above. "
                                    f"Output ONLY the concise final answer wrapped in <ANSWER>...</ANSWER> tags."
                                ),
                            },
                        ]
                        r2_prompts.append(tokenizer.apply_chat_template(ans_hist, tokenize=False, add_generation_prompt=True))
                        r2_meta.append((qi, ni, k))

            r2_outs = llm.generate(r2_prompts, ans_params, lora_request=lora_req, use_tqdm=False)
            r2_data: dict[tuple[int, int, int], dict[str, Any]] = {}
            for (qi, ni, k), out in zip(r2_meta, r2_outs):
                seq = out.outputs[0]
                gen_ids = list(seq.token_ids)
                old_lps = [float(d[tid].logprob) if (d and tid in d) else -1.0 for tid, d in zip(gen_ids, seq.logprobs or [])]
                q = batch_qs[qi]
                rew, fmt_ok = _score_item(q["benchmark"], seq.text, q["answers"], bool(q.get("answerable", True)))
                r2_data[(qi, ni, k)] = {
                    "prompt_ids": list(out.prompt_token_ids),
                    "gen_ids": gen_ids,
                    "old_lps": old_lps,
                    "raw_text": seq.text,
                    "reward": float(rew),
                    "format_ok": bool(fmt_ok),
                }

            # Phase C (AODR ONLY): Batched Greedy Active-Only Leave-One-Out Board Replays
            aodr_deltas: dict[int, torch.Tensor] = {}
            aodr_resolved: dict[int, torch.Tensor] = {}
            active_replay_count = 0
            total_agent_slots = 0
            resolved_active_count = 0
            pos_delta_count = 0
            if method in {"C_rl_aodr", "C2_rl_aodr_v2"}:
                replay_prompts: list[str] = []
                replay_keys: list[tuple[int, int, int | None]] = []
                for qi, q in enumerate(batch_qs):
                    g_agents = len(q["shards"])
                    for ni in range(n_rollouts):
                        msgs_list = [r1_data[(qi, ni, k)]["raw_text"] for k in range(g_agents)]
                        active_ks = [k for k in range(g_agents) if r1_data[(qi, ni, k)]["board_tokens"] > 0]
                        total_agent_slots += g_agents
                        if not active_ks:
                            continue
                        for skip_k in [None, *active_ks]:
                            b_sub = _build_board_text(msgs_list, skip_idx=skip_k)
                            hist_r = [
                                {"role": "system", "content": q["system_prompt"]},
                                {
                                    "role": "user",
                                    "content": (
                                        f"### SHARED BOARD FROM SPECIALIST SHARD AGENTS\n{b_sub}\n\n"
                                        f"### QUESTION\n{q['question']}\n\n"
                                        f"Synthesize the verified facts on the board and output ONLY the concise "
                                        f"final answer wrapped in <ANSWER>...</ANSWER> tags."
                                    ),
                                },
                            ]
                            replay_prompts.append(tokenizer.apply_chat_template(hist_r, tokenize=False, add_generation_prompt=True))
                            replay_keys.append((qi, ni, skip_k))
                        active_replay_count += len(active_ks)

                replay_scores: dict[tuple[int, int, int | None], float] = {}
                if replay_prompts:
                    rep_outs = llm.generate(replay_prompts, greedy_replay_params, lora_request=lora_req, use_tqdm=False)
                    for key, out in zip(replay_keys, rep_outs):
                        q = batch_qs[key[0]]
                        sc, _ = _score_item(q["benchmark"], out.outputs[0].text, q["answers"], bool(q.get("answerable", True)))
                        replay_scores[key] = float(sc)

                for qi, q in enumerate(batch_qs):
                    g_agents = len(q["shards"])
                    d_mat = torch.zeros((n_rollouts, g_agents), dtype=torch.float32)
                    res_mat = torch.zeros((n_rollouts, g_agents), dtype=torch.bool)
                    for ni in range(n_rollouts):
                        full_sc = replay_scores.get((qi, ni, None), 0.0)
                        for k in range(g_agents):
                            if r1_data[(qi, ni, k)]["board_tokens"] > 0:
                                wo_sc = replay_scores.get((qi, ni, k), full_sc)
                                d_val = full_sc - wo_sc
                                d_mat[ni, k] = d_val
                                is_res = (full_sc > 0.02) or (wo_sc > 0.02)
                                res_mat[ni, k] = is_res
                                if is_res:
                                    resolved_active_count += 1
                                if d_val > 0.02:
                                    pos_delta_count += 1
                    aodr_deltas[qi] = d_mat
                    aodr_resolved[qi] = res_mat

            # Phase D: Unbiased uniform 48-span micro_bsz=12 fp32 LoRA update
            peft_model.train()
            optimizer.zero_grad(set_to_none=True)
            train_spans: list[tuple[list[int], list[int], list[float], float]] = []
            for qi, q in enumerate(batch_qs):
                g_agents = len(q["shards"])
                rew_mat = torch.tensor(
                    [[r2_data[(qi, ni, k)]["reward"] for k in range(g_agents)] for ni in range(n_rollouts)],
                    dtype=torch.float32,
                )
                btok_mat = torch.tensor(
                    [[r1_data[(qi, ni, k)]["board_tokens"] for k in range(g_agents)] for ni in range(n_rollouts)],
                    dtype=torch.float32,
                )
                if method == "D_sft_distill":
                    roll_means = rew_mat.mean(dim=1)
                    roll_btok_norm = btok_mat.sum(dim=1) / float(max(1, g_agents * 96))
                    # Break F1 ties in favor of concise winning boards (strongest fair SFT baseline)
                    pick_score = roll_means - 0.01 * roll_btok_norm
                    best_n = int(torch.argmax(pick_score).item())
                    if float(roll_means[best_n].item()) > 0.0:
                        for k in range(g_agents):
                            if r1_data[(qi, best_n, k)]["gen_ids"]:
                                train_spans.append((r1_data[(qi, best_n, k)]["prompt_ids"], r1_data[(qi, best_n, k)]["gen_ids"], r1_data[(qi, best_n, k)]["old_lps"], 1.0))
                            if r2_data[(qi, best_n, k)]["reward"] > 0.0 and r2_data[(qi, best_n, k)]["gen_ids"]:
                                train_spans.append((r2_data[(qi, best_n, k)]["prompt_ids"], r2_data[(qi, best_n, k)]["gen_ids"], r2_data[(qi, best_n, k)]["old_lps"], 1.0))
                else:
                    ans_adv, msg_adv = _compute_method_advantages(
                        method,
                        rew_mat,
                        btok_mat,
                        aodr_deltas.get(qi),
                        aodr_resolved.get(qi),
                        max_msg_tokens=96.0,
                    )
                    for ni in range(n_rollouts):
                        for k in range(g_agents):
                            m_a = float(msg_adv[ni, k].item())
                            a_a = float(ans_adv[ni, k].item())
                            if abs(m_a) > 1e-5 and r1_data[(qi, ni, k)]["gen_ids"]:
                                train_spans.append((r1_data[(qi, ni, k)]["prompt_ids"], r1_data[(qi, ni, k)]["gen_ids"], r1_data[(qi, ni, k)]["old_lps"], m_a))
                            if abs(a_a) > 1e-5 and r2_data[(qi, ni, k)]["gen_ids"]:
                                train_spans.append((r2_data[(qi, ni, k)]["prompt_ids"], r2_data[(qi, ni, k)]["gen_ids"], r2_data[(qi, ni, k)]["old_lps"], a_a))

            valid_spans = [sp for sp in train_spans if sp[1] and (len(sp[0]) + len(sp[1]) <= 4096)]
            if len(valid_spans) > 48:
                idxs = np.random.choice(len(valid_spans), size=48, replace=False)
                valid_spans = [valid_spans[i] for i in idxs]
            valid_spans.sort(key=lambda sp: len(sp[0]) + len(sp[1]))

            total_loss_val = 0.0
            total_kl_val = 0.0
            engine_kl_vals: list[float] = []
            clip_fracs: list[float] = []
            n_spans = max(1, len(valid_spans))
            for mb_start in range(0, len(valid_spans), 12):
                mb = valid_spans[mb_start : mb_start + 12]
                mb_pairs = [(p_ids, g_ids) for p_ids, g_ids, _, _ in mb]
                curr_lps = _compute_batched_span_logprobs(peft_model, mb_pairs, pad_id, with_grad=True, use_ref=False)
                if method == "D_sft_distill":
                    mb_loss = sum((-lp.mean() for lp in curr_lps)) / float(n_spans)
                    mb_loss.backward()
                    total_loss_val += float(mb_loss.item())
                else:
                    ref_lps = _compute_batched_span_logprobs(peft_model, mb_pairs, pad_id, with_grad=False, use_ref=True)
                    mb_terms = []
                    mb_kl = 0.0
                    for (_, g_ids, old_lps, adv_val), curr_lp, ref_lp in zip(mb, curr_lps, ref_lps):
                        old_lp_t = torch.tensor(old_lps[: len(g_ids)], dtype=torch.float32, device=curr_lp.device)
                        log_ratio = (curr_lp - old_lp_t).clamp(-10.0, 10.0)
                        ratio = torch.exp(log_ratio)
                        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                        adv_t = torch.tensor(adv_val, dtype=torch.float32, device=curr_lp.device)
                        pg_loss = -torch.minimum(ratio * adv_t, clipped * adv_t).mean()
                        ref_lr = (ref_lp - curr_lp).clamp(-10.0, 10.0)
                        kl_loss = ((torch.exp(ref_lr) - 1.0) - ref_lr).mean()
                        mb_terms.append(pg_loss + kl_beta * kl_loss)
                        mb_kl += float(kl_loss.item())
                        with torch.no_grad():
                            engine_kl_vals.append(float(((ratio - 1.0) - log_ratio).mean().item()))
                            clip_fracs.append(float(((ratio > 1.0 + clip_eps) | (ratio < 1.0 - clip_eps)).float().mean().item()))
                    mb_loss = sum(mb_terms) / float(n_spans)
                    mb_loss.backward()
                    total_loss_val += float(mb_loss.item())
                    total_kl_val += mb_kl / float(n_spans)

            grad_norm = 0.0
            if valid_spans:
                grad_norm = float(torch.nn.utils.clip_grad_norm_([p for p in peft_model.parameters() if p.requires_grad], 1.0).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                next_lora_dir = tmp_lora_root / f"step_{step + 1}"
                peft_model.save_pretrained(str(next_lora_dir))
                lora_req = LoRARequest(f"{method}_s{step + 1}", lora_id_base + step + 1, str(next_lora_dir))
                old_dir = tmp_lora_root / f"step_{step - 1}"
                if step >= 1 and old_dir.exists():
                    shutil.rmtree(old_dir, ignore_errors=True)

            all_r = [v["reward"] for v in r2_data.values()]
            all_fmt = [float(v["format_ok"]) for v in r2_data.values()]
            solved_fmt = [v["reward"] for v in r2_data.values() if v["format_ok"]]
            ev_msgs = [v for v in r1_data.values() if v["oracle_has_evidence"]]
            non_ev_msgs = [v for v in r1_data.values() if not v["oracle_has_evidence"]]
            tsr = sum(1 for v in non_ev_msgs if v["is_silent"]) / max(1, len(non_ev_msgs))
            fsr = sum(1 for v in ev_msgs if v["is_silent"]) / max(1, len(ev_msgs))
            mean_btok = float(np.mean([sum(r1_data[(qi, ni, k)]["board_tokens"] for k in range(len(batch_qs[qi]["shards"]))) for qi in range(len(batch_qs)) for ni in range(n_rollouts)]))
            row = {
                "step": step,
                "method": method,
                "step_sec": round(time.perf_counter() - t_step0, 2),
                "n_spans": len(valid_spans),
                "n_candidate_spans": len(train_spans),
                "loss": round(total_loss_val, 5),
                "kl_ref": round(total_kl_val, 5),
                "engine_kl": round(float(np.mean(engine_kl_vals)), 5) if engine_kl_vals else 0.0,
                "clip_fraction": round(float(np.mean(clip_fracs)), 4) if clip_fracs else 0.0,
                "grad_norm": round(grad_norm, 4),
                "mean_reward": round(float(np.mean(all_r)), 4),
                "format_pass_rate": round(float(np.mean(all_fmt)), 4),
                "solved_given_format": round(float(np.mean(solved_fmt)), 4) if solved_fmt else 0.0,
                "true_silence_rate": round(tsr, 4),
                "false_silence_rate": round(fsr, 4),
                "mean_board_tokens": round(mean_btok, 1),
                "active_replay_fraction": round(active_replay_count / max(1, total_agent_slots), 4) if method in {"C_rl_aodr", "C2_rl_aodr_v2"} else 0.0,
                "resolved_active_fraction": round(resolved_active_count / max(1, active_replay_count), 4) if method in {"C_rl_aodr", "C2_rl_aodr_v2"} else 0.0,
                "pos_delta_active_fraction": round(pos_delta_count / max(1, active_replay_count), 4) if method in {"C_rl_aodr", "C2_rl_aodr_v2"} else 0.0,
            }
            curve_rows.append(row)
            with curve_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            steps_done += 1

        peft_model.save_pretrained(str(out_dir))
        m_wall = time.perf_counter() - m_t0
        m_summary = {
            "method": method,
            "steps_completed": steps_done,
            "target_steps": num_steps,
            "halted_by_watchdog": m_halted,
            "method_wall_seconds": round(m_wall, 2),
            "adapter_vol_dir": str(out_dir),
            "step0_metrics": curve_rows[0] if curve_rows else {},
            "final_step_metrics": curve_rows[-1] if curve_rows else {},
        }
        (out_dir / "train_summary.json").write_text(json.dumps(m_summary, indent=2), encoding="utf-8")
        vol.commit()
        suite_runs.append(m_summary)
        shutil.rmtree(tmp_lora_root, ignore_errors=True)

    total_wall = time.perf_counter() - start_wall
    return {
        "model_id": model_id,
        "model_slug": model_slug,
        "init_seconds": round(init_sec, 2),
        "total_wall_seconds": round(total_wall, 2),
        "approx_usd": round(total_wall * usd_per_sec, 3),
        "suite_halted_by_watchdog": suite_halted,
        "preflight_four_mask_linearity": preflight,
        "runs": suite_runs,
    }


@app.function(
    image=train_image,
    gpu="H100",
    timeout=7200,
    volumes={MOUNT_DIR: vol},
)
def run_stage2_multilora_eval(
    eval_payload_relpath: str,
    *,
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    adapter_map_json: str = "{}",  # {"D_sft_distill": "/vol/stage2/adapters/qwen25_7b/D_sft_distill", ...}
    output_relpath: str = "runs/stage2_eval_raw.jsonl",
    max_run_usd: float = 4.60,
    usd_per_sec: float = 0.001264,
    max_model_len: int = 32768,
    commit_every: int = 25,
) -> dict[str, Any]:
    """Evaluate base + all trained LoRA adapters inside ONE persistent H100 vLLM APC container."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    start_wall = time.perf_counter()
    max_wall_sec = max(120.0, (max_run_usd / usd_per_sec) * 0.92)
    vol.reload()

    adapter_map: dict[str, str] = json.loads(adapter_map_json)
    payload_path = Path(MOUNT_DIR) / eval_payload_relpath
    tasks: list[dict[str, Any]] = [
        json.loads(ln) for ln in payload_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]

    out_path = Path(MOUNT_DIR) / output_relpath
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_ids.add(str(json.loads(ln)["task_id"]))
                except Exception:
                    pass
    pending = [t for t in tasks if str(t["task_id"]) not in done_ids]

    t_init0 = time.perf_counter()
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        enable_prefix_caching=True,
        enable_lora=bool(adapter_map),
        max_lora_rank=16,
        max_loras=max(8, len(adapter_map)),
        max_model_len=max_model_len,
        gpu_memory_utilization=0.90,
        trust_remote_code=False,
    )
    init_sec = time.perf_counter() - t_init0
    tokenizer = llm.get_tokenizer()

    lora_reqs: dict[str, LoRARequest] = {}
    for idx, (pol_name, adapter_dir) in enumerate(sorted(adapter_map.items()), start=1):
        cfg_file = Path(adapter_dir) / "adapter_config.json"
        if not cfg_file.exists():
            raise FileNotFoundError(f"Expected trained LoRA adapter for '{pol_name}' at '{adapter_dir}', not found!")
        lora_reqs[pol_name] = LoRARequest(pol_name, idx, adapter_dir)

    completed = 0
    halted_by_watchdog = False
    ans_params = SamplingParams(temperature=0.0, max_tokens=128)

    for task in pending:
        if (time.perf_counter() - start_wall) >= max_wall_sec:
            halted_by_watchdog = True
            break

        task_id = str(task["task_id"])
        pol_name = str(task["policy_name"])
        lora_req = lora_reqs.get(pol_name)
        g_agents = int(task["g_agents"])
        num_rounds = int(task.get("num_rounds", 1))
        max_msg_tokens = int(task.get("max_msg_tokens", 128))
        system_prompt = task["system_prompt"]
        r1_directive = task["round1_directive"]
        followup_directive = task["followup_round_directive"]
        question = task["question"]
        shards = task["shards"]
        allow_unans_prompt = bool(task.get("allow_unanswerable_prompt", False))
        gold_answerable = bool(task.get("answerable", True))

        board_reserve = min(10240, max(1024, g_agents * (max_msg_tokens + 16)))
        max_shard_tokens = max(1024, max_model_len - board_reserve - (num_rounds * (max_msg_tokens + 64)) - 1024)

        agent_histories: list[list[dict[str, str]]] = []
        trunc_flags: list[bool] = []
        for s in shards:
            stxt, was_tr = _truncate_text(tokenizer, s["text"], max_shard_tokens)
            trunc_flags.append(was_tr)
            agent_histories.append(
                [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"You are Agent {s['shard_idx']} of {g_agents}.\n"
                            f"### PRIVATE CONTEXT SHARD\n{stxt}\n\n"
                            f"### QUESTION\n{question}\n\n"
                            f"### ROUND 1 INSTRUCTION\n{r1_directive}"
                        ),
                    },
                ]
            )

        msg_params = SamplingParams(temperature=0.0, max_tokens=max_msg_tokens, logprobs=5)
        round_messages: list[dict[str, Any]] = []
        round_barriers_ms: list[float] = []
        last_board_text = ""
        last_own_msgs = ["" for _ in range(g_agents)]
        board_was_trunc = False

        for r_idx in range(num_rounds):
            prompts = [tokenizer.apply_chat_template(h, tokenize=False, add_generation_prompt=True) for h in agent_histories]
            t0 = time.perf_counter()
            outs = llm.generate(prompts, msg_params, lora_request=lora_req, use_tqdm=False)
            round_barriers_ms.append((time.perf_counter() - t0) * 1000.0)

            board_lines: list[str] = []
            for k, o in enumerate(outs):
                raw_txt = o.outputs[0].text if o.outputs else ""
                last_own_msgs[k] = raw_txt
                p_len = len(o.prompt_token_ids) if getattr(o, "prompt_token_ids", None) else 0
                cached = int(getattr(o, "num_cached_tokens", 0) or 0)
                gen_toks = len(o.outputs[0].token_ids) if o.outputs else 0
                if raw_txt.strip() and not _is_strict_silent(raw_txt):
                    board_lines.append(f"[Agent {k}]: {raw_txt.strip()}")
                round_messages.append(
                    {
                        "round_idx": r_idx,
                        "agent_idx": k,
                        "raw_text": raw_txt,
                        "oracle_has_evidence": bool(shards[k]["oracle_has_evidence"]),
                        "oracle_hop_indices": shards[k].get("oracle_hop_indices", []),
                        "prompt_tokens": p_len,
                        "cached_prefill_tokens": cached,
                        "uncached_prefill_tokens": max(0, p_len - cached),
                        "gen_tokens": gen_toks,
                    }
                )

            raw_b = "\n".join(board_lines) if board_lines else "[Board is empty — no agent posted evidence.]"
            last_board_text, board_was_trunc = _truncate_text(tokenizer, raw_b, board_reserve)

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
            " If the combined evidence does not support any answer, output <ANSWER><UNANSWERABLE/></ANSWER>."
            if allow_unans_prompt
            else ""
        )
        all_g_prompts = [
            tokenizer.apply_chat_template(
                [
                    *agent_histories[k],
                    {"role": "assistant", "content": last_own_msgs[k]},
                    {
                        "role": "user",
                        "content": (
                            f"### SHARED BOARD FROM PEERS\n{last_board_text}\n\n"
                            f"### FINAL QUESTION\n{question}\n\n"
                            f"Combine your private shard and the shared board above. "
                            f"Output ONLY the concise final answer wrapped in <ANSWER>...</ANSWER> tags.{unans_clause}"
                        ),
                    },
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for k in range(g_agents)
        ]

        t_a0 = time.perf_counter()
        all_g_outs = llm.generate(all_g_prompts, ans_params, lora_request=lora_req, use_tqdm=False)
        all_g_barrier_ms = (time.perf_counter() - t_a0) * 1000.0

        all_g_answers = []
        for k, o in enumerate(all_g_outs):
            p_len = len(o.prompt_token_ids) if getattr(o, "prompt_token_ids", None) else 0
            cached = int(getattr(o, "num_cached_tokens", 0) or 0)
            all_g_answers.append(
                {
                    "agent_idx": k,
                    "raw_text": o.outputs[0].text if o.outputs else "",
                    "prompt_tokens": p_len,
                    "cached_prefill_tokens": cached,
                    "uncached_prefill_tokens": max(0, p_len - cached),
                    "gen_tokens": len(o.outputs[0].token_ids) if o.outputs else 0,
                }
            )

        one_prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"### SHARED BOARD FROM SPECIALIST SHARD AGENTS\n{last_board_text}\n\n"
                        f"### QUESTION\n{question}\n\n"
                        f"Synthesize the verified facts on the board and output ONLY the concise final answer "
                        f"wrapped in <ANSWER>...</ANSWER> tags.{unans_clause}"
                    ),
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        t_o0 = time.perf_counter()
        one_outs = llm.generate([one_prompt], ans_params, lora_request=lora_req, use_tqdm=False)
        one_barrier_ms = (time.perf_counter() - t_o0) * 1000.0
        o0 = one_outs[0]
        p1 = len(o0.prompt_token_ids) if getattr(o0, "prompt_token_ids", None) else 0
        c1 = int(getattr(o0, "num_cached_tokens", 0) or 0)

        rec = {
            "task_id": task_id,
            "task_meta": {
                "task_id": task_id,
                "benchmark": task["benchmark"],
                "tier": task["tier"],
                "item_id": task["item_id"],
                "category": task["category"],
                "policy_name": pol_name,
                "g_agents": g_agents,
                "num_rounds": num_rounds,
                "model_id": model_id,
                "answers_gold": task["answers"],
                "answerable": gold_answerable,
                "allow_unanswerable_prompt": allow_unans_prompt,
                "board_truncated": board_was_trunc,
                "any_shard_truncated": any(trunc_flags),
            },
            "question": question,
            "board_text": last_board_text,
            "round_barriers_ms": round_barriers_ms,
            "messages": round_messages,
            "all_g_barrier_ms": all_g_barrier_ms,
            "all_g_answers": all_g_answers,
            "one_reader_barrier_ms": one_barrier_ms,
            "one_reader_answer": {
                "agent_idx": 0,
                "raw_text": o0.outputs[0].text if o0.outputs else "",
                "prompt_tokens": p1,
                "cached_prefill_tokens": c1,
                "uncached_prefill_tokens": max(0, p1 - c1),
                "gen_tokens": len(o0.outputs[0].token_ids) if o0.outputs else 0,
            },
        }
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        completed += 1
        if completed % max(1, commit_every) == 0:
            vol.commit()

    vol.commit()
    total_wall = time.perf_counter() - start_wall
    return {
        "completed_this_call": completed,
        "already_completed_before_call": len(done_ids),
        "total_tasks": len(tasks),
        "halted_by_watchdog": halted_by_watchdog,
        "init_seconds": round(init_sec, 2),
        "wall_seconds": round(total_wall, 2),
        "approx_usd": round(total_wall * usd_per_sec, 3),
        "output_vol_path": str(out_path),
    }


@app.local_entrypoint()
def entrypoint(
    mode: str = "train",
    payload_relpath: str = "payloads/stage2_train_tier1.jsonl",
    output_relpath: str = "runs/stage2_eval_raw.jsonl",
    method: str = "C_rl_aodr",
    methods_csv: str = "",
    save_name: str = "",
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    model_slug: str = "qwen25_7b",
    num_steps: int = 60,
    max_run_usd: float = 1.50,
    adapter_map_json: str = "{}",
    result_local_json: str = "",
) -> None:
    if mode == "train":
        res: Any = run_stage2_posttrain.remote(
            payload_relpath,
            method=method,
            model_id=model_id,
            model_slug=model_slug,
            num_steps=num_steps,
            max_run_usd=max_run_usd,
            save_name=save_name,
        )
    elif mode == "train_suite":
        m_tuple = tuple(m.strip() for m in methods_csv.split(",") if m.strip()) if methods_csv else ("D_sft_distill", "B1_rl_como_loo", "B2_rl_flat_tax", "C_rl_aodr")
        res = run_stage2_train_suite.remote(
            payload_relpath,
            methods=m_tuple,
            model_id=model_id,
            model_slug=model_slug,
            num_steps=num_steps,
            max_run_usd=max_run_usd,
        )
    elif mode == "train_all":
        methods = ("D_sft_distill", "B1_rl_como_loo", "B2_rl_flat_tax", "C_rl_aodr")
        handles = [
            run_stage2_posttrain.spawn(
                payload_relpath,
                method=m,
                model_id=model_id,
                model_slug=model_slug,
                num_steps=num_steps,
                max_run_usd=max_run_usd,
            )
            for m in methods
        ]
        results = [h.get() for h in handles]
        res = {
            "model_id": model_id,
            "model_slug": model_slug,
            "num_steps": num_steps,
            "total_approx_usd": round(sum(r["approx_usd"] for r in results), 3),
            "runs": results,
        }
    elif mode == "eval":
        amap_str = adapter_map_json
        if amap_str.startswith("@"):
            amap_str = Path(amap_str[1:]).read_text(encoding="utf-8")
        res = run_stage2_multilora_eval.remote(
            payload_relpath,
            model_id=model_id,
            adapter_map_json=amap_str,
            output_relpath=output_relpath,
            max_run_usd=max_run_usd,
        )
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'train', 'train_all', or 'eval'.")

    print(json.dumps(res, indent=2))
    if result_local_json:
        Path(result_local_json).parent.mkdir(parents=True, exist_ok=True)
        Path(result_local_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
