"""Numerical RL pre-flight checks for span-masked policy gradients and LoRA weight syncing."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GradientLinearityResult:
    passed: bool
    dtype_name: str
    fp32_logprob_reduction: bool
    additive_rel_error: float
    weighted_rel_error: float
    threshold: float
    grad_norm_union: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class LoRASyncProbeResult:
    passed: bool
    num_steps: int
    pristine_max_abs_diff: float
    pristine_rel_update_loss: float
    incremental_max_abs_diff: float
    incremental_rel_update_loss: float
    threshold: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class EngineKLDriftResult:
    passed: bool
    max_abs_logprob_diff: float
    mean_forward_kl: float
    ratio_clip_fraction: float
    max_kl_threshold: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class TinyCausalLM(nn.Module):
    """Minimal causal transformer for fast CPU pre-flight verification of span-masked GRPO gradients."""

    def __init__(self, vocab_size: int = 128, d_model: int = 32, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(256, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = input_ids.shape
        pos_ids = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, seqlen)
        x = self.embed(input_ids) + self.pos(pos_ids)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seqlen, device=input_ids.device)
        h = self.blocks(x, mask=causal_mask)
        return self.lm_head(h)


def _flatten_grads(model: nn.Module) -> torch.Tensor:
    parts = []
    for p in model.parameters():
        if p.requires_grad:
            if p.grad is None:
                parts.append(torch.zeros_like(p, dtype=torch.float32).reshape(-1))
            else:
                parts.append(p.grad.detach().float().reshape(-1))
    return torch.cat(parts)


def _masked_pg_grad(
    model: nn.Module,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    token_weights: torch.Tensor,
    *,
    fp32_logprob_reduction: bool = True,
) -> torch.Tensor:
    model.zero_grad(set_to_none=True)
    logits = model(input_ids)
    if fp32_logprob_reduction:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        tok_lp = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
        loss = -(tok_lp * token_weights.float()).sum()
    else:
        log_probs = F.log_softmax(logits, dim=-1)
        tok_lp = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
        loss = -(tok_lp * token_weights.to(tok_lp.dtype)).sum()
    loss.backward()
    return _flatten_grads(model)


def run_four_mask_gradient_linearity_probe(
    model: nn.Module | None = None,
    *,
    dtype: torch.dtype = torch.bfloat16,
    fp32_logprob_reduction: bool = True,
    threshold: float = 0.02,
    seed: int = 7,
) -> GradientLinearityResult:
    """Check gradient additivity across disjoint message/answer masks and their linear combinations."""
    torch.manual_seed(seed)
    probe_model = TinyCausalLM() if model is None else model
    device = next(probe_model.parameters()).device
    probe_model = probe_model.to(device=device, dtype=dtype)
    probe_model.eval()

    vocab_size = (
        probe_model.lm_head.out_features
        if hasattr(probe_model, "lm_head")
        else 128
    )
    bsz, seqlen = 4, 24
    input_ids = torch.randint(0, vocab_size, (bsz, seqlen), device=device)
    target_ids = torch.randint(0, vocab_size, (bsz, seqlen), device=device)

    adv = torch.randn((bsz, seqlen), device=device, dtype=torch.float32)
    m1 = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
    m2 = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
    m1[:, 4:12] = 1.0
    m2[:, 14:22] = 1.0

    w1 = m1 * adv
    w2 = m2 * adv
    w3 = (m1 + m2) * adv
    w4 = (2.0 * m1 + 0.5 * m2) * adv

    g1 = _masked_pg_grad(probe_model, input_ids, target_ids, w1, fp32_logprob_reduction=fp32_logprob_reduction)
    g2 = _masked_pg_grad(probe_model, input_ids, target_ids, w2, fp32_logprob_reduction=fp32_logprob_reduction)
    g3 = _masked_pg_grad(probe_model, input_ids, target_ids, w3, fp32_logprob_reduction=fp32_logprob_reduction)
    g4 = _masked_pg_grad(probe_model, input_ids, target_ids, w4, fp32_logprob_reduction=fp32_logprob_reduction)

    norm3 = float(g3.norm().item())
    norm4 = float(g4.norm().item())
    add_err = float(((g1 + g2) - g3).norm().item() / max(norm3, 1e-12))
    wgt_err = float(((2.0 * g1 + 0.5 * g2) - g4).norm().item() / max(norm4, 1e-12))

    passed = (add_err < threshold) and (wgt_err < threshold) and (norm3 > 0.0)
    return GradientLinearityResult(
        passed=passed,
        dtype_name=str(dtype),
        fp32_logprob_reduction=fp32_logprob_reduction,
        additive_rel_error=add_err,
        weighted_rel_error=wgt_err,
        threshold=threshold,
        grad_norm_union=norm3,
    )


def run_pristine_lora_sync_probe(
    *,
    dim: int = 256,
    rank: int = 8,
    num_steps: int = 50,
    step_scale: float = 1e-4,
    threshold: float = 1e-4,
    seed: int = 11,
) -> LoRASyncProbeResult:
    """Compare pristine-base LoRA rebuild against incremental bf16 merging over repeated steps."""
    gen = torch.Generator().manual_seed(seed)
    w_base_fp32 = torch.randn((dim, dim), generator=gen, dtype=torch.float32) * 0.5
    a_fp32 = torch.zeros((rank, dim), dtype=torch.float32)
    b_fp32 = torch.randn((dim, rank), generator=gen, dtype=torch.float32) * 0.1

    w_incremental_bf16 = w_base_fp32.to(torch.bfloat16).clone()
    total_delta_fp32 = torch.zeros_like(w_base_fp32)

    for _ in range(num_steps):
        da = torch.randn((rank, dim), generator=gen, dtype=torch.float32) * step_scale
        step_delta = b_fp32 @ da
        a_fp32 = a_fp32 + da
        total_delta_fp32 = total_delta_fp32 + step_delta
        w_incremental_bf16 = (w_incremental_bf16.float() + step_delta).to(torch.bfloat16)

    w_true_fp32 = w_base_fp32 + total_delta_fp32
    w_pristine_fp32 = w_base_fp32 + (b_fp32 @ a_fp32)

    delta_norm = float(total_delta_fp32.norm().item())
    pristine_applied = w_pristine_fp32 - w_base_fp32
    pristine_max_abs = float((pristine_applied - total_delta_fp32).abs().max().item())
    pristine_rel_loss = float((pristine_applied - total_delta_fp32).norm().item() / max(delta_norm, 1e-12))

    w_base_bf16 = w_base_fp32.to(torch.bfloat16)
    incr_applied = w_incremental_bf16.float() - w_base_bf16.float()
    incr_max_abs = float((incr_applied - total_delta_fp32).abs().max().item())
    incr_rel_loss = float((incr_applied - total_delta_fp32).norm().item() / max(delta_norm, 1e-12))

    single_cast_diff = float((w_pristine_fp32.to(torch.bfloat16).float() - w_true_fp32.to(torch.bfloat16).float()).abs().max().item())
    passed = (pristine_max_abs < threshold) and (single_cast_diff == 0.0)

    return LoRASyncProbeResult(
        passed=passed,
        num_steps=num_steps,
        pristine_max_abs_diff=pristine_max_abs,
        pristine_rel_update_loss=pristine_rel_loss,
        incremental_max_abs_diff=incr_max_abs,
        incremental_rel_update_loss=incr_rel_loss,
        threshold=threshold,
    )


def run_engine_kl_drift_probe(
    trainer_logprobs: torch.Tensor,
    engine_logprobs: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    max_kl_threshold: float = 0.05,
) -> EngineKLDriftResult:
    """Measure trainer-vs-vLLM logprob mismatch and importance-ratio clip fraction."""
    if trainer_logprobs.shape != engine_logprobs.shape:
        raise ValueError("trainer_logprobs and engine_logprobs must have identical shapes.")
    diff = (trainer_logprobs.float() - engine_logprobs.float()).abs()
    log_ratio = trainer_logprobs.float() - engine_logprobs.float()
    ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))
    # Schulman k3 unbiased positive KL estimator: (r - 1) - log(r)
    kl = (ratio - 1.0) - log_ratio
    clip_frac = float(((ratio > 1.0 + clip_eps) | (ratio < 1.0 - clip_eps)).float().mean().item())
    mean_kl = float(kl.mean().item())
    max_diff = float(diff.max().item())
    return EngineKLDriftResult(
        passed=(mean_kl <= max_kl_threshold),
        max_abs_logprob_diff=max_diff,
        mean_forward_kl=mean_kl,
        ratio_clip_fraction=clip_frac,
        max_kl_threshold=max_kl_threshold,
    )
