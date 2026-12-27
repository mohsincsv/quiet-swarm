"""Vectorized PyTorch advantage estimators for cooperative multi-agent swarms.

Implements five competing credit-assignment mechanisms cleanly separated into answer-span
and message-span advantages:
  1. Team-GRPO (shared rollout mean reward)
  2. CoMO Rollout-LOO (both raw Appendix A.1 N/(N-1) scaling and finite-N variance-corrected)
  3. Flat-Tax GRPO (unconditional length penalty -> Cooperative Paralysis control)
  4. AEP-GRPO (Asymmetric Externality-Priced Rollout-LOO: taxes board tokens only when peer lift <= eps)
  5. AODR-GRPO (Active-Only Difference Replay: exact Delta=0 anchor for silent agents + exact
     leave-one-message-out causal lift on active speakers minus physical board externality)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SpanAdvantages:
    """Span-separated advantages for GRPO policy updates."""

    ans_adv: torch.Tensor  # shape (N, G)
    msg_adv: torch.Tensor  # shape (N, G)
    diagnostics: dict[str, float]


def safe_standardize(x: torch.Tensor, dim: int = 0, eps: float = 1e-6) -> torch.Tensor:
    """Zero-mean unit-std normalization that safely maps zero-variance slices to exact 0.0."""
    mean = x.mean(dim=dim, keepdim=True)
    centered = x - mean
    # Use population std (unbiased=False) matching GRPO group normalization
    std = centered.pow(2).mean(dim=dim, keepdim=True).sqrt()
    zero_var = std <= eps
    safe_denom = torch.where(zero_var, torch.ones_like(std), std + eps)
    out = centered / safe_denom
    return torch.where(zero_var, torch.zeros_like(out), out)


def compute_peer_mean(rewards: torch.Tensor) -> torch.Tensor:
    """Compute r_bar_{i,-k} = (1 / (G - 1)) * sum_{j != k} r_{i,j} for shape (N, G)."""
    if rewards.ndim != 2:
        raise ValueError(f"Expected 2D tensor (N, G), got shape {tuple(rewards.shape)}")
    _, g_agents = rewards.shape
    if g_agents < 2:
        raise ValueError(f"Peer mean requires G >= 2 agents, got G={g_agents}")
    row_sum = rewards.sum(dim=1, keepdim=True)
    return (row_sum - rewards) / float(g_agents - 1)


def compute_team_grpo_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> SpanAdvantages:
    """Shared team reward baseline (no agent/span credit isolation)."""
    team_r = rewards.mean(dim=1, keepdim=True)  # (N, 1)
    team_adv = safe_standardize(team_r, dim=0, eps=eps).expand_as(rewards)
    return SpanAdvantages(
        ans_adv=team_adv,
        msg_adv=team_adv.clone(),
        diagnostics={"team_reward_mean": float(team_r.mean().item())},
    )


def compute_como_loo_advantages(
    rewards: torch.Tensor,
    *,
    omega: float = 1.0,
    fix_finite_n_scale: bool = True,
    eps: float = 1e-6,
) -> SpanAdvantages:
    """CoMO zero-decode Rollout-LOO estimator (Alg. 1 with delta=0).

    When fix_finite_n_scale=False, reproduces CoMO Appendix A.1's exact raw formula
    C_hat_{i,k} = (N/(N-1)) * (r_bar_{i,-k} - mu_{-k}) divided by sigma(r_bar_{-k}),
    which inflates A_CMR by N/(N-1) (1.333x at N=4). Setting fix_finite_n_scale=True
    standardizes C_hat cleanly to unit variance independent of N.
    """
    n_rollouts, _ = rewards.shape
    if n_rollouts < 2:
        raise ValueError(f"Rollout-LOO requires N >= 2 rollouts, got N={n_rollouts}")

    a_self = safe_standardize(rewards, dim=0, eps=eps)
    r_peer = compute_peer_mean(rewards)  # (N, G)
    mu_peer = r_peer.mean(dim=0, keepdim=True)
    loo_factor = float(n_rollouts) / float(n_rollouts - 1)
    c_hat = loo_factor * (r_peer - mu_peer)

    if fix_finite_n_scale:
        a_cmr = safe_standardize(c_hat, dim=0, eps=eps)
    else:
        std_peer = (r_peer - mu_peer).pow(2).mean(dim=0, keepdim=True).sqrt()
        zero_var = std_peer <= eps
        a_cmr = torch.where(zero_var, torch.zeros_like(c_hat), c_hat / (std_peer + eps))

    return SpanAdvantages(
        ans_adv=a_self,
        msg_adv=a_self + omega * a_cmr,
        diagnostics={
            "loo_scale_factor": loo_factor,
            "a_cmr_std": float(a_cmr.std(unbiased=False).item()),
            "fix_finite_n_scale": float(fix_finite_n_scale),
        },
    )


def compute_flat_tax_advantages(
    rewards: torch.Tensor,
    board_tokens: torch.Tensor,
    *,
    max_msg_tokens: float = 128.0,
    lambda_tok: float = 0.25,
    omega: float = 1.0,
    eps: float = 1e-6,
) -> SpanAdvantages:
    """Unconditional message length penalty on top of CoMO rollout-LOO advantages."""
    base = compute_como_loo_advantages(rewards, omega=omega, fix_finite_n_scale=True, eps=eps)
    norm_len = (board_tokens.float() / max(max_msg_tokens, 1.0)).clamp(min=0.0, max=2.0)
    tax = lambda_tok * norm_len
    msg_adv = base.msg_adv - tax
    return SpanAdvantages(
        ans_adv=base.ans_adv,
        msg_adv=msg_adv,
        diagnostics={
            "mean_tax": float(tax.mean().item()),
            "active_frac": float((board_tokens > 0).float().mean().item()),
        },
    )


def compute_aep_advantages(
    rewards: torch.Tensor,
    board_tokens: torch.Tensor,
    *,
    max_msg_tokens: float = 128.0,
    lambda_ext: float = 0.30,
    alpha_active: float = 0.05,
    omega: float = 1.0,
    lift_threshold: float = 0.02,
    tau_gate: float = 0.05,
    eps: float = 1e-6,
) -> SpanAdvantages:
    """Asymmetric externality-priced rollout-LOO: taxes board tokens when peer lift <= lift_threshold."""
    base = compute_como_loo_advantages(rewards, omega=omega, fix_finite_n_scale=True, eps=eps)
    r_peer = compute_peer_mean(rewards)
    raw_lift = r_peer - r_peer.mean(dim=0, keepdim=True)

    # Gate -> 1.0 when raw_lift <= 0 (chatter), -> 0.0 when raw_lift >> lift_threshold (evidence)
    tax_gate = torch.sigmoid((lift_threshold - raw_lift) / max(tau_gate, 1e-4))
    is_active = (board_tokens > 0).float()
    norm_len = (board_tokens.float() / max(max_msg_tokens, 1.0)).clamp(min=0.0, max=2.0)
    pigouvian_tax = is_active * (alpha_active + lambda_ext * norm_len) * tax_gate

    return SpanAdvantages(
        ans_adv=base.ans_adv,
        msg_adv=base.msg_adv - pigouvian_tax,
        diagnostics={
            "mean_tax_gate": float(tax_gate.mean().item()),
            "mean_pigouvian_tax": float(pigouvian_tax.mean().item()),
            "active_frac": float(is_active.mean().item()),
        },
    )


def compute_aodr_advantages(
    rewards: torch.Tensor,
    board_tokens: torch.Tensor,
    replay_peer_rewards_without_k: torch.Tensor,
    *,
    max_msg_tokens: float = 128.0,
    lambda_ext: float = 0.15,
    alpha_active: float = 0.03,
    beta_self: float = 0.20,
    rms_floor: float = 0.05,
    preserve_zero_anchor: bool = True,
    protect_positive_lift: bool = True,
    lift_protect_eps: float = 0.04,
    unresolved_ext_scale: float = 0.25,
    eps: float = 1e-6,
) -> SpanAdvantages:
    """Uncentered Active-Only Difference Replay (AODR) with optional positive-lift protection."""
    if replay_peer_rewards_without_k.shape != rewards.shape:
        raise ValueError(
            f"replay_peer_rewards_without_k shape {tuple(replay_peer_rewards_without_k.shape)} "
            f"must match rewards shape {tuple(rewards.shape)}"
        )

    a_self = safe_standardize(rewards, dim=0, eps=eps)
    r_peer = compute_peer_mean(rewards)
    silent_mask = board_tokens <= 0

    # Replace any NaN entries on silent positions safely before subtraction
    clean_replay = torch.where(silent_mask, r_peer, replay_peer_rewards_without_k)
    causal_delta = torch.where(silent_mask, torch.zeros_like(r_peer), r_peer - clean_replay)

    norm_len = (board_tokens.float() / max(max_msg_tokens, 1.0)).clamp(min=0.0, max=2.0)
    base_ext_cost = torch.where(
        silent_mask,
        torch.zeros_like(norm_len),
        alpha_active + lambda_ext * norm_len,
    )
    resolved_mask = (r_peer > 0.02) | (clean_replay > 0.02)
    raw_ext_cost = torch.where(resolved_mask, base_ext_cost, unresolved_ext_scale * base_ext_cost)
    if protect_positive_lift:
        pos_lift = (~silent_mask) & (causal_delta > lift_protect_eps)
        ext_cost = torch.where(pos_lift, torch.minimum(raw_ext_cost, 0.5 * causal_delta), raw_ext_cost)
    else:
        ext_cost = raw_ext_cost

    net_utility = causal_delta - ext_cost

    if preserve_zero_anchor:
        rms = net_utility.pow(2).mean().sqrt().clamp(min=rms_floor)
        a_msg_core = net_utility / rms
    else:
        a_msg_core = safe_standardize(net_utility, dim=0, eps=eps)

    msg_adv = a_msg_core + beta_self * a_self
    active_frac = float((~silent_mask).float().mean().item())
    return SpanAdvantages(
        ans_adv=a_self,
        msg_adv=msg_adv,
        diagnostics={
            "active_replay_fraction": active_frac,
            "replay_compute_savings": 1.0 - active_frac,
            "mean_causal_delta_active": float(
                causal_delta[~silent_mask].mean().item() if (~silent_mask).any() else 0.0
            ),
            "mean_net_utility_active": float(
                net_utility[~silent_mask].mean().item() if (~silent_mask).any() else 0.0
            ),
            "silent_utility_max_abs": float(
                net_utility[silent_mask].abs().max().item() if silent_mask.any() else 0.0
            ),
        },
    )


def compute_aodr_v2_advantages(
    rewards: torch.Tensor,
    board_tokens: torch.Tensor,
    replay_full_board_rewards: torch.Tensor,
    replay_without_k_rewards: torch.Tensor,
    *,
    max_msg_tokens: float = 96.0,
    delta_scale: float = 1.5,
    alpha_chatter: float = 0.12,
    lambda_chatter: float = 0.38,
    resolve_eps: float = 0.02,
    lift_eps: float = 0.02,
    omega: float = 1.0,
    adv_clip: float = 3.0,
    eps: float = 1e-6,
) -> SpanAdvantages:
    """Two-sided uncensored Active-Only Difference Replay (AODR).

    Combines cooperative rollout-LOO credit (A_self + omega * A_CMR) with exact
    leave-one-message-out board lift on active speakers, taxing chatter only on
    counterfactually observable boards where full or ablated replay exceeds resolve_eps.
    """
    base = compute_como_loo_advantages(rewards, omega=omega, fix_finite_n_scale=True, eps=eps)
    silent_mask = board_tokens <= 0
    clean_wo = torch.where(silent_mask, replay_full_board_rewards, replay_without_k_rewards)
    delta = torch.where(silent_mask, torch.zeros_like(rewards), replay_full_board_rewards - clean_wo)
    resolved = (replay_full_board_rewards > resolve_eps) | (clean_wo > resolve_eps)

    norm_len = (board_tokens.float() / max(max_msg_tokens, 1.0)).clamp(min=0.0, max=2.0)
    chatter_mask = (~silent_mask) & (resolved | (delta < -lift_eps)) & (delta <= lift_eps)
    chatter_tax = torch.where(chatter_mask, alpha_chatter + lambda_chatter * norm_len, torch.zeros_like(norm_len))

    msg_adv = (base.msg_adv + delta_scale * delta - chatter_tax).clamp(-adv_clip, adv_clip)
    active_frac = float((~silent_mask).float().mean().item())
    return SpanAdvantages(
        ans_adv=base.ans_adv,
        msg_adv=msg_adv,
        diagnostics={
            "active_replay_fraction": active_frac,
            "resolved_active_fraction": float(resolved[~silent_mask].float().mean().item() if (~silent_mask).any() else 0.0),
            "positive_delta_active_fraction": float((delta[~silent_mask] > lift_eps).float().mean().item() if (~silent_mask).any() else 0.0),
            "taxed_chatter_fraction": float(chatter_mask.float().mean().item()),
        },
    )
