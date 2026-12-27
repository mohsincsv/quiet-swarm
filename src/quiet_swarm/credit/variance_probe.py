"""Analytical + Monte-Carlo variance diagnostic comparing CoMO Rollout-LOO vs Active-Only Difference Replay (AODR).

Directly addresses CoMO Appendix A.1's unmeasured variance confession ("We do not measure this
difference in variance"). Strictly a numerical estimator diagnostic—never a capability claim.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from quiet_swarm.credit.estimators import (
    compute_aep_advantages,
    compute_aodr_advantages,
    compute_como_loo_advantages,
    compute_flat_tax_advantages,
)


@dataclass
class EstimatorVarianceReport:
    g_agents: int
    n_rollouts: int
    k_evidence: int
    chatter_prob: float
    como_loo_sign_accuracy_evidence: float
    como_loo_sign_accuracy_chatter: float
    flat_tax_evidence_suppression_rate: float
    aep_sign_accuracy_chatter: float
    aodr_static_sign_accuracy_evidence: float
    aodr_protected_sign_accuracy_evidence: float
    aodr_sign_accuracy_chatter: float
    como_loo_grad_snr_evidence: float
    aodr_static_grad_snr_evidence: float
    aodr_protected_grad_snr_evidence: float
    aodr_replay_fraction: float


def run_credit_variance_diagnostic(
    *,
    g_agents: int = 16,
    n_rollouts: int = 4,
    k_evidence: int = 2,
    chatter_prob: float = 0.35,
    evidence_speak_prob: float = 0.65,
    chatter_distraction_penalty: float = 0.04,
    num_trials: int = 400,
    seed: int = 42,
) -> EstimatorVarianceReport:
    """Measure exact estimator sign accuracy and SNR under controlled multi-hop board dynamics."""
    rng = np.random.default_rng(seed)

    como_ev_correct = 0
    como_ev_total = 0
    como_ch_correct = 0
    como_ch_total = 0

    flat_ev_neg = 0
    flat_ev_total = 0

    aep_ch_correct = 0
    aep_ch_total = 0

    aodr_static_ev_correct = 0
    aodr_prot_ev_correct = 0
    aodr_ev_total = 0
    aodr_ch_correct = 0
    aodr_ch_total = 0

    como_ev_samples: list[float] = []
    aodr_static_ev_samples: list[float] = []
    aodr_prot_ev_samples: list[float] = []
    replay_fracs: list[float] = []

    for _ in range(num_trials):
        speaks = np.zeros((n_rollouts, g_agents), dtype=bool)
        speaks[:, :k_evidence] = rng.random((n_rollouts, k_evidence)) < evidence_speak_prob
        speaks[:, k_evidence:] = rng.random((n_rollouts, g_agents - k_evidence)) < chatter_prob

        board_tokens = np.where(speaks, rng.integers(48, 128, size=(n_rollouts, g_agents)), 0).astype(np.float32)

        def eval_board_reward(active_mask: np.ndarray) -> np.ndarray:
            ev_present = active_mask[:, :k_evidence].all(axis=1).astype(np.float32)
            partial = 0.15 * (active_mask[:, :k_evidence].sum(axis=1) / float(k_evidence))
            n_chatter = active_mask[:, k_evidence:].sum(axis=1).astype(np.float32)
            base_r = np.clip(0.85 * ev_present + partial - chatter_distraction_penalty * n_chatter, 0.0, 1.0)
            return base_r

        base_r = eval_board_reward(speaks)
        noise = rng.normal(0.0, 0.03, size=(n_rollouts, g_agents)).astype(np.float32)
        rewards = np.clip(base_r[:, None] + noise, 0.0, 1.0)

        replay_without = np.full((n_rollouts, g_agents), np.nan, dtype=np.float32)
        for i in range(n_rollouts):
            for k in range(g_agents):
                if speaks[i, k]:
                    masked = speaks[i : i + 1].copy()
                    masked[0, k] = False
                    replay_without[i, k] = float(eval_board_reward(masked)[0])

        r_t = torch.from_numpy(rewards)
        tok_t = torch.from_numpy(board_tokens)
        rep_t = torch.from_numpy(replay_without)

        como = compute_como_loo_advantages(r_t, omega=1.0, fix_finite_n_scale=True)
        flat = compute_flat_tax_advantages(r_t, tok_t, lambda_tok=0.35)
        aep = compute_aep_advantages(r_t, tok_t, lambda_ext=0.30)
        aodr_static = compute_aodr_advantages(
            r_t, tok_t, rep_t, lambda_ext=0.12, alpha_active=0.03, beta_self=0.0, protect_positive_lift=False
        )
        aodr_prot = compute_aodr_advantages(
            r_t, tok_t, rep_t, lambda_ext=0.12, alpha_active=0.03, beta_self=0.0, protect_positive_lift=True
        )

        replay_fracs.append(aodr_prot.diagnostics["active_replay_fraction"])

        for i in range(n_rollouts):
            if speaks[i, :k_evidence].all():
                for k in range(k_evidence):
                    como_ev_total += 1
                    flat_ev_total += 1
                    aodr_ev_total += 1
                    c_val = float(como.msg_adv[i, k].item())
                    f_val = float(flat.msg_adv[i, k].item())
                    as_val = float(aodr_static.msg_adv[i, k].item())
                    ap_val = float(aodr_prot.msg_adv[i, k].item())
                    como_ev_samples.append(c_val)
                    aodr_static_ev_samples.append(as_val)
                    aodr_prot_ev_samples.append(ap_val)
                    if c_val > 0.0:
                        como_ev_correct += 1
                    if f_val < 0.0:
                        flat_ev_neg += 1
                    if as_val > 0.0:
                        aodr_static_ev_correct += 1
                    if ap_val > 0.0:
                        aodr_prot_ev_correct += 1

            for k in range(k_evidence, g_agents):
                if speaks[i, k]:
                    como_ch_total += 1
                    aep_ch_total += 1
                    aodr_ch_total += 1
                    if float(como.msg_adv[i, k].item()) < 0.0:
                        como_ch_correct += 1
                    if float(aep.msg_adv[i, k].item()) < 0.0:
                        aep_ch_correct += 1
                    if float(aodr_prot.msg_adv[i, k].item()) < 0.0:
                        aodr_ch_correct += 1

    def _snr(vals: list[float]) -> float:
        if len(vals) < 2:
            return 0.0
        arr = np.asarray(vals, dtype=np.float64)
        std = float(arr.std())
        return float(arr.mean() / std) if std > 1e-9 else float(arr.mean() * 1e6)

    return EstimatorVarianceReport(
        g_agents=g_agents,
        n_rollouts=n_rollouts,
        k_evidence=k_evidence,
        chatter_prob=chatter_prob,
        como_loo_sign_accuracy_evidence=como_ev_correct / max(como_ev_total, 1),
        como_loo_sign_accuracy_chatter=como_ch_correct / max(como_ch_total, 1),
        flat_tax_evidence_suppression_rate=flat_ev_neg / max(flat_ev_total, 1),
        aep_sign_accuracy_chatter=aep_ch_correct / max(aep_ch_total, 1),
        aodr_static_sign_accuracy_evidence=aodr_static_ev_correct / max(aodr_ev_total, 1),
        aodr_protected_sign_accuracy_evidence=aodr_prot_ev_correct / max(aodr_ev_total, 1),
        aodr_sign_accuracy_chatter=aodr_ch_correct / max(aodr_ch_total, 1),
        como_loo_grad_snr_evidence=_snr(como_ev_samples),
        aodr_static_grad_snr_evidence=_snr(aodr_static_ev_samples),
        aodr_protected_grad_snr_evidence=_snr(aodr_prot_ev_samples),
        aodr_replay_fraction=float(np.mean(replay_fracs)),
    )
