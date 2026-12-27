"""Span-masked GRPO policy-gradient loss and masked LoRA SFT loss."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from quiet_swarm.rl.sanity_probes import run_engine_kl_drift_probe, run_four_mask_gradient_linearity_probe


@dataclass
class GRPOConfig:
    estimator: str = "aodr"  # team | como_loo | flat_tax | aep | aodr
    clip_eps: float = 0.2
    kl_beta: float = 0.02
    lr: float = 2e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    lora_rank: int = 16
    lora_alpha: int = 32
    max_msg_tokens: int = 128
    lambda_ext: float = 0.15
    alpha_active: float = 0.03


@dataclass
class StepMetrics:
    loss: float
    policy_loss: float
    kl_penalty: float
    mean_ratio: float
    clip_fraction: float
    grad_norm: float
    format_pass_rate: float
    solved_given_format: float


def compute_span_masked_grpo_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    msg_mask: torch.Tensor,
    ans_mask: torch.Tensor,
    msg_advantages: torch.Tensor,
    ans_advantages: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute fp32 span-separated clipped GRPO objective with unbiased k3 KL penalty.

    Args:
        logits: (B, T, V) model logits (any dtype; cast to fp32 before log_softmax)
        target_ids: (B, T) shifted target token IDs
        old_logprobs: (B, T) behavior policy logprobs from rollout engine
        ref_logprobs: (B, T) frozen reference policy logprobs
        msg_mask: (B, T) binary float mask over agent message span tokens
        ans_mask: (B, T) binary float mask over final answer span tokens
        msg_advantages: (B,) per-sequence message advantage
        ans_advantages: (B,) per-sequence answer advantage
    """
    log_probs = F.log_softmax(logits.float(), dim=-1)
    curr_lp = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)

    m_mask = msg_mask.float()
    a_mask = ans_mask.float()
    if ((m_mask > 0) & (a_mask > 0)).any():
        raise ValueError("msg_mask and ans_mask must be strictly disjoint.")

    active_mask = (m_mask + a_mask).clamp(max=1.0)
    token_adv = m_mask * msg_advantages.float().unsqueeze(-1) + a_mask * ans_advantages.float().unsqueeze(-1)

    log_ratio = (curr_lp - old_logprobs.float()).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    surr1 = ratio * token_adv
    surr2 = clipped_ratio * token_adv
    pg_loss_tok = -torch.minimum(surr1, surr2)

    # Unbiased Schulman k3 KL penalty against frozen reference model
    ref_log_ratio = (ref_logprobs.float() - curr_lp).clamp(-10.0, 10.0)
    kl_tok = (torch.exp(ref_log_ratio) - 1.0) - ref_log_ratio

    denom = active_mask.sum().clamp(min=1.0)
    policy_loss = (pg_loss_tok * active_mask).sum() / denom
    kl_loss = (kl_tok * active_mask).sum() / denom
    total_loss = policy_loss + kl_beta * kl_loss

    with torch.no_grad():
        drift = run_engine_kl_drift_probe(
            curr_lp[active_mask > 0] if (active_mask > 0).any() else curr_lp.reshape(-1),
            old_logprobs.float()[active_mask > 0] if (active_mask > 0).any() else old_logprobs.float().reshape(-1),
            clip_eps=clip_eps,
        )

    return total_loss, {
        "loss": float(total_loss.item()),
        "policy_loss": float(policy_loss.item()),
        "kl_penalty": float(kl_loss.item()),
        "mean_ratio": float((ratio * active_mask).sum().item() / denom.item()),
        "clip_fraction": drift.ratio_clip_fraction,
        "engine_kl": drift.mean_forward_kl,
    }


def compute_sft_masked_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute fp32 masked negative log-likelihood loss for SFT."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    nll = -log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    m = loss_mask.float()
    return (nll * m).sum() / m.sum().clamp(min=1.0)


def verify_trainer_preflight(model: nn.Module, *, dtype: torch.dtype = torch.bfloat16) -> None:
    """Abort training if 4-mask gradient linearity exceeds tolerance."""
    res = run_four_mask_gradient_linearity_probe(model=model, dtype=dtype, fp32_logprob_reduction=True)
    if not res.passed:
        raise RuntimeError(
            f"4-mask gradient linearity check failed: additive_err={res.additive_rel_error:.4%}, "
            f"weighted_err={res.weighted_rel_error:.4%} (limit < {res.threshold:.2%})."
        )
