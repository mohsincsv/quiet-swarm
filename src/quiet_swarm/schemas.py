"""Typed data schemas for quiet-swarm benchmarks, protocol traces, and hardware telemetry."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class SilenceStatus(str, Enum):
    STRICT_SILENT = "strict_silent"
    LEAKY_SILENT = "leaky_silent"
    ACTIVE_SPEECH = "active_speech"
    EMPTY = "empty"


@dataclass
class ContextUnit:
    """Atomic unit of context (a chat session, paragraph, graph edge chunk, or document span)."""

    unit_id: str
    text: str
    is_evidence: bool = False
    hop_index: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkItem:
    """Unmodified community benchmark item with deterministic ground truth and oracle unit IDs."""

    benchmark: str
    item_id: str
    tier: str  # tier1_fit | tier2_dev | tier3_holdout | tier3_zeroshot
    question: str
    answers: list[str]
    answerable: bool = True
    category: str = "default"
    units: list[ContextUnit] = field(default_factory=list)
    oracle_unit_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ShardView:
    """Disjoint partition of a BenchmarkItem assigned to a single agent k in {0..G-1}."""

    shard_idx: int
    total_agents: int
    unit_ids: list[str]
    text: str
    oracle_has_evidence: bool
    oracle_hop_indices: list[int] = field(default_factory=list)
    approx_tokens: int = 0


@dataclass
class AgentMessage:
    """Single agent emission in communication round t."""

    round_idx: int
    agent_idx: int
    raw_text: str
    board_text: str
    silence_status: SilenceStatus
    strict_format_pass: bool
    gen_tokens: int
    board_tokens: int
    silent_prob_step0: float | None = None
    cached_prefill_tokens: int = 0
    uncached_prefill_tokens: int = 0
    latency_ms: float = 0.0
    oracle_has_evidence: bool = False
    premature_guess: bool = False
    counterfactual_delta: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["silence_status"] = self.silence_status.value
        return d


@dataclass
class BoardState:
    """Compiled shared board after stripping strictly silent emissions."""

    round_idx: int
    rendered_text: str
    total_agents: int
    active_agents: int
    strict_silent_agents: int
    leaky_silent_agents: int
    board_tokens: int
    evidence_board_tokens: int
    speaker_indices: list[int] = field(default_factory=list)

    @property
    def board_signal_density(self) -> float:
        if self.board_tokens <= 0:
            return 0.0
        return float(self.evidence_board_tokens) / float(self.board_tokens)


@dataclass
class AgentAnswer:
    """Final answer emission in Round 2 (either All-G decentralized or 1-Reader synthesizer)."""

    agent_idx: int
    reader_mode: str  # "all_g" | "one_reader"
    raw_text: str
    extracted_answer: str
    strict_format_pass: bool
    gen_tokens: int
    cached_prefill_tokens: int = 0
    uncached_prefill_tokens: int = 0
    latency_ms: float = 0.0
    f1: float = 0.0
    em: float = 0.0
    set_f1: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RolloutRecord:
    """Complete query rollout across communication rounds + final answer phase."""

    run_id: str
    benchmark: str
    tier: str
    item_id: str
    category: str
    model_id: str
    policy_name: str
    g_agents: int
    num_rounds: int
    reader_mode: str  # "all_g" | "one_reader"
    messages: list[AgentMessage]
    answers: list[AgentAnswer]
    round_barrier_ms: list[float]
    answer_barrier_ms: float
    mean_f1: float
    mean_em: float
    format_pass_rate: float
    solved_given_format_f1: float | None
    true_silence_rate: float | None
    false_silence_rate: float | None
    premature_guess_rate: float | None
    board_tokens_total: int
    board_signal_density: float
    total_cached_prefill_tokens: int
    total_uncached_prefill_tokens: int
    total_decode_tokens: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "benchmark": self.benchmark,
            "tier": self.tier,
            "item_id": self.item_id,
            "category": self.category,
            "model_id": self.model_id,
            "policy_name": self.policy_name,
            "g_agents": self.g_agents,
            "num_rounds": self.num_rounds,
            "reader_mode": self.reader_mode,
            "messages": [m.to_dict() for m in self.messages],
            "answers": [a.to_dict() for a in self.answers],
            "round_barrier_ms": self.round_barrier_ms,
            "answer_barrier_ms": self.answer_barrier_ms,
            "mean_f1": self.mean_f1,
            "mean_em": self.mean_em,
            "format_pass_rate": self.format_pass_rate,
            "solved_given_format_f1": self.solved_given_format_f1,
            "true_silence_rate": self.true_silence_rate,
            "false_silence_rate": self.false_silence_rate,
            "premature_guess_rate": self.premature_guess_rate,
            "board_tokens_total": self.board_tokens_total,
            "board_signal_density": self.board_signal_density,
            "total_cached_prefill_tokens": self.total_cached_prefill_tokens,
            "total_uncached_prefill_tokens": self.total_uncached_prefill_tokens,
            "total_decode_tokens": self.total_decode_tokens,
            "metadata": self.metadata,
        }
