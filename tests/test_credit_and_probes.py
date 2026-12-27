"""Unit tests for credit estimators, variance diagnostics, and numerical RL probes."""

from __future__ import annotations

import pytest
import torch

from quiet_swarm.credit.estimators import (
    compute_aep_advantages,
    compute_aodr_advantages,
    compute_aodr_v2_advantages,
    compute_como_loo_advantages,
    compute_flat_tax_advantages,
    compute_team_grpo_advantages,
)
from quiet_swarm.credit.variance_probe import run_credit_variance_diagnostic
from quiet_swarm.rl.grpo_trainer import compute_sft_masked_loss, compute_span_masked_grpo_loss, verify_trainer_preflight
from quiet_swarm.rl.sanity_probes import (
    TinyCausalLM,
    run_engine_kl_drift_probe,
    run_four_mask_gradient_linearity_probe,
    run_pristine_lora_sync_probe,
)


def test_zero_variance_guard_all_estimators() -> None:
    rewards = torch.full((4, 6), 0.5)
    board_tokens = torch.zeros((4, 6))
    replay = torch.full((4, 6), float("nan"))

    for out in (
        compute_team_grpo_advantages(rewards),
        compute_como_loo_advantages(rewards, fix_finite_n_scale=True),
        compute_como_loo_advantages(rewards, fix_finite_n_scale=False),
        compute_flat_tax_advantages(rewards, board_tokens),
        compute_aep_advantages(rewards, board_tokens),
        compute_aodr_advantages(rewards, board_tokens, replay),
    ):
        assert torch.isfinite(out.ans_adv).all()
        assert torch.isfinite(out.msg_adv).all()
        assert float(out.ans_adv.abs().max().item()) == 0.0
        assert float(out.msg_adv.abs().max().item()) == 0.0


def test_como_finite_n_inflation_exposed() -> None:
    # At N=4, raw CoMO Appendix A.1 LOO formula scales A_CMR by 4/3 = 1.3333x relative to fixed unit-std
    rewards = torch.tensor(
        [
            [0.9, 0.8, 0.7, 0.8],
            [0.1, 0.2, 0.1, 0.2],
            [0.8, 0.7, 0.9, 0.7],
            [0.2, 0.1, 0.2, 0.1],
        ],
        dtype=torch.float32,
    )
    raw = compute_como_loo_advantages(rewards, omega=1.0, fix_finite_n_scale=False)
    fixed = compute_como_loo_advantages(rewards, omega=1.0, fix_finite_n_scale=True)
    assert raw.diagnostics["a_cmr_std"] == pytest.approx(4.0 / 3.0, rel=1e-2)
    assert fixed.diagnostics["a_cmr_std"] == pytest.approx(1.0, rel=1e-2)


def test_aodr_silence_identity_and_all_chatter_negative_sign() -> None:
    # Even if 100% of rollouts for a distractor agent chatter (agent 2 & 3), AODR's known exact
    # silence anchor (U(<SILENT/>) === 0) gives strictly negative msg_adv to every chatter rollout!
    rewards = torch.full((4, 4), 0.8)
    board_tokens = torch.tensor(
        [
            [64.0, 0.0, 80.0, 96.0],
            [64.0, 0.0, 72.0, 90.0],
            [64.0, 0.0, 88.0, 100.0],
            [64.0, 0.0, 60.0, 110.0],
        ]
    )
    # Agent 0 is pivotal evidence (without it peer reward drops 0.8 -> 0.1);
    # Agent 1 is silent (NaN replay ignored identically);
    # Agents 2 & 3 are useless chatter (without them peer reward stays 0.8 or improves to 0.85).
    replay = torch.tensor(
        [
            [0.1, float("nan"), 0.80, 0.85],
            [0.1, float("nan"), 0.80, 0.85],
            [0.1, float("nan"), 0.80, 0.85],
            [0.1, float("nan"), 0.80, 0.85],
        ]
    )
    res = compute_aodr_advantages(rewards, board_tokens, replay, beta_self=0.0, preserve_zero_anchor=True)
    assert res.diagnostics["silent_utility_max_abs"] == 0.0
    assert (res.msg_adv[:, 0] > 0.0).all()  # pivotal evidence strictly positive
    assert (res.msg_adv[:, 1] == 0.0).all()  # silent strictly anchored at 0
    assert (res.msg_adv[:, 2] < 0.0).all()  # chatter strictly negative even though all 4 rollouts spoke!
    assert (res.msg_adv[:, 3] < 0.0).all()


def test_aodr_censored_replay_attenuation() -> None:
    # Row 0: resolved board (r_peer=0.8), redundant speaker (replay=0.8) gets full 1.0x externality tax.
    # Row 1: doubly-zero unsolved board (r_peer=0.0, replay=0.0) gets attenuated 0.25x tax, preventing
    # Cooperative Paralysis on intermediate Hop-1 evidence while keeping noise negative.
    rewards = torch.tensor([[0.8, 0.8], [0.0, 0.0]], dtype=torch.float32)
    board_tokens = torch.tensor([[64.0, 0.0], [64.0, 0.0]], dtype=torch.float32)
    replay = torch.tensor([[0.8, float("nan")], [0.0, float("nan")]], dtype=torch.float32)
    res = compute_aodr_advantages(
        rewards, board_tokens, replay, beta_self=0.0, preserve_zero_anchor=True, unresolved_ext_scale=0.25
    )
    assert float(res.msg_adv[0, 0].item()) < 0.0
    assert float(res.msg_adv[1, 0].item()) < 0.0
    assert abs(float(res.msg_adv[1, 0].item())) == pytest.approx(0.25 * abs(float(res.msg_adv[0, 0].item())), rel=1e-4)


def test_aodr_v2_two_sided_uncensored_properties() -> None:
    # Rollout 0 & 1: resolved board (full=0.8), agent 0 pivotal (wo=0.0 -> delta=+0.8), agent 2 redundant chatter (wo=0.8 -> delta=0.0)
    # Rollout 2 & 3: unsolved board (full=0.0, wo=0.0), agent 0 spoke Hop-1 (censored -> zero tax!), agent 1 silent (False Silence -> penalized via CoMO lift!)
    rewards = torch.tensor(
        [
            [0.8, 0.8, 0.8],
            [0.8, 0.8, 0.8],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    board_tokens = torch.tensor(
        [
            [48.0, 48.0, 64.0],
            [48.0, 48.0, 64.0],
            [48.0, 0.0, 64.0],
            [48.0, 0.0, 64.0],
        ],
        dtype=torch.float32,
    )
    full_b = torch.tensor([[0.8, 0.8, 0.8], [0.8, 0.8, 0.8], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
    wo_k = torch.tensor([[0.0, 0.0, 0.8], [0.0, 0.0, 0.8], [0.0, float("nan"), 0.0], [0.0, float("nan"), 0.0]], dtype=torch.float32)
    res = compute_aodr_v2_advantages(rewards, board_tokens, full_b, wo_k)
    # Pivotal evidence on resolved board gets strong boost over redundant chatter
    assert float(res.msg_adv[0, 0].item()) > float(res.msg_adv[0, 2].item()) + 1.0
    # False silence (agent 1 in rows 2,3) gets strongly negative cooperative lift (unlike v1!)
    assert float(res.msg_adv[2, 1].item()) < -1.0
    # Unsolved censored speaker (agent 0 in rows 2,3) suffers ZERO chatter tax compared to silent agent 1!
    assert float(res.msg_adv[2, 0].item()) == pytest.approx(float(res.msg_adv[2, 1].item()), abs=1e-5)


def test_variance_probe_aodr_beats_rollout_loo() -> None:
    rep = run_credit_variance_diagnostic(g_agents=16, n_rollouts=4, k_evidence=2, num_trials=200, seed=42)
    assert rep.aodr_protected_sign_accuracy_evidence > rep.como_loo_sign_accuracy_evidence
    assert rep.aodr_sign_accuracy_chatter > 0.99
    assert rep.aodr_protected_grad_snr_evidence > rep.como_loo_grad_snr_evidence
    assert 0.0 < rep.aodr_replay_fraction < 0.6


def test_congestion_protected_aodr_recovers_g64_phase_transition() -> None:
    rep64 = run_credit_variance_diagnostic(g_agents=64, n_rollouts=4, k_evidence=2, num_trials=150, seed=43)
    assert rep64.aodr_protected_sign_accuracy_evidence > rep64.aodr_static_sign_accuracy_evidence
    assert rep64.aodr_protected_sign_accuracy_evidence > rep64.como_loo_sign_accuracy_evidence
    assert rep64.aodr_sign_accuracy_chatter > 0.95


def test_four_mask_gradient_linearity_and_pristine_lora_sync() -> None:
    lin = run_four_mask_gradient_linearity_probe(dtype=torch.bfloat16, fp32_logprob_reduction=True)
    assert lin.passed is True
    assert lin.additive_rel_error < 0.02
    assert lin.weighted_rel_error < 0.02

    sync = run_pristine_lora_sync_probe(num_steps=50, step_scale=1e-4, threshold=1e-4)
    assert sync.passed is True
    assert sync.pristine_max_abs_diff < 1e-4
    assert sync.incremental_rel_update_loss > 0.25
    assert sync.incremental_rel_update_loss > sync.pristine_rel_update_loss * 100.0

    tiny = TinyCausalLM(vocab_size=64, d_model=16, n_heads=2, n_layers=1)
    verify_trainer_preflight(tiny, dtype=torch.bfloat16)

    logits = torch.randn((2, 10, 64), requires_grad=True)
    targets = torch.randint(0, 64, (2, 10))
    old_lp = torch.full((2, 10), -4.0)
    ref_lp = torch.full((2, 10), -4.0)
    msg_m = torch.zeros((2, 10))
    ans_m = torch.zeros((2, 10))
    msg_m[:, 2:5] = 1.0
    ans_m[:, 6:9] = 1.0
    loss, stats = compute_span_masked_grpo_loss(
        logits, targets, old_lp, ref_lp, msg_m, ans_m, torch.tensor([1.0, -1.0]), torch.tensor([0.5, -0.5])
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert "clip_fraction" in stats

    bad_ans_m = ans_m.clone()
    bad_ans_m[:, 4] = 1.0
    with pytest.raises(ValueError):
        compute_span_masked_grpo_loss(
            logits.detach(), targets, old_lp, ref_lp, msg_m, bad_ans_m, torch.ones(2), torch.ones(2)
        )

    sft_loss = compute_sft_masked_loss(logits.detach(), targets, msg_m + ans_m)
    assert float(sft_loss.item()) > 0.0

    kl = run_engine_kl_drift_probe(torch.tensor([-1.0, -2.0]), torch.tensor([-1.01, -1.99]))
    assert kl.passed is True
