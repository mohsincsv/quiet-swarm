"""Zero-training deterministic and logprob-calibrated gates + ScaleMAS-style top-K substrate router."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from quiet_swarm.protocol import SILENT_TOKEN, approx_token_count
from quiet_swarm.schemas import AgentMessage, SilenceStatus

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "of", "in", "to", "for", "with", "on", "at", "by", "from", "as",
        "and", "or", "but", "if", "that", "this", "it", "what", "which",
        "who", "whom", "when", "where", "why", "how", "did", "do", "does",
    }
)


def _tokenize_content(text: str) -> list[str]:
    return [tok for tok in _WORD_RE.findall(text.lower()) if tok not in _STOPWORDS and len(tok) > 1]


def bm25_query_score(query: str, document: str, *, k1: float = 1.5, b: float = 0.75, avgdl: float = 40.0) -> float:
    """Lightweight deterministic BM25-like lexical overlap score for 1-line heuristic baseline."""
    q_terms = set(_tokenize_content(query))
    if not q_terms:
        return 0.0
    d_tokens = _tokenize_content(document)
    if not d_tokens:
        return 0.0
    tf = Counter(d_tokens)
    dl = float(len(d_tokens))
    score = 0.0
    for term in q_terms:
        freq = tf.get(term, 0)
        if freq > 0:
            denom = freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            score += (freq * (k1 + 1.0)) / denom
    return score / math.sqrt(float(len(q_terms)))


def apply_logprob_silence_gate(messages: list[AgentMessage], tau: float) -> list[AgentMessage]:
    """B2 Calibrated Logprob Gate: force <SILENT/> whenever step-0 P(<SILENT/>) >= tau."""
    gated: list[AgentMessage] = []
    for m in messages:
        if m.silent_prob_step0 is not None and m.silent_prob_step0 >= tau:
            gated.append(
                AgentMessage(
                    round_idx=m.round_idx,
                    agent_idx=m.agent_idx,
                    raw_text=SILENT_TOKEN,
                    board_text="",
                    silence_status=SilenceStatus.STRICT_SILENT,
                    strict_format_pass=True,
                    gen_tokens=1,
                    board_tokens=0,
                    silent_prob_step0=m.silent_prob_step0,
                    cached_prefill_tokens=m.cached_prefill_tokens,
                    uncached_prefill_tokens=m.uncached_prefill_tokens,
                    latency_ms=m.latency_ms,
                    oracle_has_evidence=m.oracle_has_evidence,
                    premature_guess=False,
                    counterfactual_delta=m.counterfactual_delta,
                )
            )
        else:
            gated.append(m)
    return gated


def apply_bm25_gate(messages: list[AgentMessage], query: str, min_score: float = 0.35) -> list[AgentMessage]:
    """Filter active messages below a lexical BM25 relevance threshold."""
    gated: list[AgentMessage] = []
    for m in messages:
        if m.silence_status == SilenceStatus.STRICT_SILENT or not m.board_text:
            gated.append(m)
            continue
        score = bm25_query_score(query, m.board_text)
        if score < min_score:
            gated.append(
                AgentMessage(
                    round_idx=m.round_idx,
                    agent_idx=m.agent_idx,
                    raw_text=SILENT_TOKEN,
                    board_text="",
                    silence_status=SilenceStatus.STRICT_SILENT,
                    strict_format_pass=True,
                    gen_tokens=m.gen_tokens,
                    board_tokens=0,
                    silent_prob_step0=m.silent_prob_step0,
                    cached_prefill_tokens=m.cached_prefill_tokens,
                    uncached_prefill_tokens=m.uncached_prefill_tokens,
                    latency_ms=m.latency_ms,
                    oracle_has_evidence=m.oracle_has_evidence,
                    premature_guess=False,
                )
            )
        else:
            gated.append(m)
    return gated


def apply_max_token_cap(messages: list[AgentMessage], max_tokens: int = 24) -> list[AgentMessage]:
    """Truncate active board messages to at most max_tokens."""
    capped: list[AgentMessage] = []
    for m in messages:
        if m.silence_status == SilenceStatus.STRICT_SILENT or not m.board_text:
            capped.append(m)
            continue
        words = m.board_text.split()
        max_words = max(1, int(max_tokens / 1.33))
        truncated = " ".join(words[:max_words])
        capped.append(
            AgentMessage(
                round_idx=m.round_idx,
                agent_idx=m.agent_idx,
                raw_text=m.raw_text,
                board_text=truncated,
                silence_status=m.silence_status,
                strict_format_pass=m.strict_format_pass,
                gen_tokens=min(m.gen_tokens, max_tokens),
                board_tokens=min(approx_token_count(truncated), max_tokens),
                silent_prob_step0=m.silent_prob_step0,
                cached_prefill_tokens=m.cached_prefill_tokens,
                uncached_prefill_tokens=m.uncached_prefill_tokens,
                latency_ms=m.latency_ms,
                oracle_has_evidence=m.oracle_has_evidence,
                premature_guess=m.premature_guess,
            )
        )
    return capped


def top_k_substrate_route(messages: list[AgentMessage], query: str, top_k: int = 4) -> list[AgentMessage]:
    """Retain only the top-K active messages ranked by query BM25 relevance."""
    active = [m for m in messages if m.silence_status != SilenceStatus.STRICT_SILENT and m.board_text]
    if len(active) <= top_k:
        return messages
    scored = sorted(
        active,
        key=lambda m: (bm25_query_score(query, m.board_text), -(m.silent_prob_step0 or 0.0)),
        reverse=True,
    )
    keep_ids = {(m.round_idx, m.agent_idx) for m in scored[:top_k]}
    routed: list[AgentMessage] = []
    for m in messages:
        if (m.round_idx, m.agent_idx) in keep_ids:
            routed.append(m)
        else:
            routed.append(
                AgentMessage(
                    round_idx=m.round_idx,
                    agent_idx=m.agent_idx,
                    raw_text=SILENT_TOKEN,
                    board_text="",
                    silence_status=SilenceStatus.STRICT_SILENT,
                    strict_format_pass=True,
                    gen_tokens=m.gen_tokens,
                    board_tokens=0,
                    silent_prob_step0=m.silent_prob_step0,
                    cached_prefill_tokens=m.cached_prefill_tokens,
                    uncached_prefill_tokens=m.uncached_prefill_tokens,
                    latency_ms=m.latency_ms,
                    oracle_has_evidence=m.oracle_has_evidence,
                    premature_guess=False,
                )
            )
    return routed


@dataclass
class TauSweepPoint:
    tau: float
    true_silence_rate: float
    false_silence_rate: float
    board_token_ratio: float
    youden_j: float


def sweep_logprob_tau_curve(
    messages: list[AgentMessage],
    taus: list[float] | None = None,
) -> list[TauSweepPoint]:
    """Sweep P(<SILENT/>) >= tau thresholds and compute TSR, FSR, token ratio, and Youden's J."""
    grid = taus if taus is not None else [round(0.05 * i, 2) for i in range(1, 20)]
    base_board_tokens = max(1, sum(m.board_tokens for m in messages))
    ev_msgs = [m for m in messages if m.oracle_has_evidence]
    non_ev_msgs = [m for m in messages if not m.oracle_has_evidence]

    points: list[TauSweepPoint] = []
    for tau in grid:
        gated = apply_logprob_silence_gate(messages, tau)
        g_ev = [m for m in gated if m.oracle_has_evidence]
        g_non_ev = [m for m in gated if not m.oracle_has_evidence]
        tsr = (
            sum(1 for m in g_non_ev if m.silence_status == SilenceStatus.STRICT_SILENT) / len(non_ev_msgs)
            if non_ev_msgs
            else 0.0
        )
        fsr = (
            sum(1 for m in g_ev if m.silence_status == SilenceStatus.STRICT_SILENT) / len(ev_msgs)
            if ev_msgs
            else 0.0
        )
        tok_ratio = sum(m.board_tokens for m in gated) / float(base_board_tokens)
        points.append(
            TauSweepPoint(
                tau=tau,
                true_silence_rate=tsr,
                false_silence_rate=fsr,
                board_token_ratio=tok_ratio,
                youden_j=tsr - fsr,
            )
        )
    return points
