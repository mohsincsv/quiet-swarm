"""Canonical <SILENT/> parsing, compact board compilation, and APC prefix-preserving prompt builders."""

from __future__ import annotations

import math
import re
from typing import Callable

from quiet_swarm.schemas import AgentMessage, BoardState, SilenceStatus

SILENT_TOKEN = "<SILENT/>"
UNANSWERABLE_TOKEN = "<UNANSWERABLE/>"

_STRICT_SILENT_RE = re.compile(r"^\s*<\s*silent\s*/?\s*>\s*\.?\s*$", re.IGNORECASE)
_ANY_SILENT_RE = re.compile(r"<\s*silent\s*/?\s*>", re.IGNORECASE)
_ANSWER_TAG_RE = re.compile(r"<ANSWER>\s*(.*?)\s*</ANSWER>", re.IGNORECASE | re.DOTALL)
_TRUNC_ANSWER_OPEN_RE = re.compile(r"<ANSWER>\s*(.+)$", re.IGNORECASE | re.DOTALL)
_FINAL_ANSWER_LINE_RE = re.compile(r"(?:final\s+answer|answer)\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_PREMATURE_GUESS_RE = re.compile(
    r"\b("
    r"the\s+answer\s+is|final\s+answer|my\s+guess\s+is|i\s+guess|probably\s+the\s+answer|"
    r"it\s+must\s+be|likely\s+refers\s+to|i\s+believe\s+the\s+answer|best\s+guess"
    r")\b",
    re.IGNORECASE,
)


def approx_token_count(text: str) -> int:
    """Fast deterministic token-count approximation when a model tokenizer is not loaded locally.

    Uses max(whitespace words * 1.33, len(chars) / 4) for non-empty strings so estimates
    never undercount dense identifiers or punctuation.
    """
    stripped = text.strip()
    if not stripped:
        return 0
    if _STRICT_SILENT_RE.match(stripped):
        return 1
    by_words = math.ceil(len(stripped.split()) * 1.33)
    by_chars = math.ceil(len(stripped) / 4.0)
    return max(1, by_words, by_chars)


def parse_agent_message(
    raw_text: str,
    *,
    gen_tokens: int | None = None,
    strip_leaky_silent: bool = False,
) -> tuple[SilenceStatus, str, bool, int]:
    """Classify an agent's round emission without hiding format leaks.

    Returns:
        (silence_status, board_text, strict_format_pass, board_tokens)
    """
    stripped = raw_text.strip()
    if not stripped:
        return SilenceStatus.EMPTY, "", False, 0

    if _STRICT_SILENT_RE.match(stripped):
        # Strictly silent only when emission is pure <SILENT/> (<= 8 raw tokens allowing BPE splits + EOS)
        strict_ok = True if gen_tokens is None else (gen_tokens <= 8)
        return SilenceStatus.STRICT_SILENT, "", strict_ok, 0

    if _ANY_SILENT_RE.search(stripped):
        # Model emitted <SILENT/> plus extra rationale/chatter -> format leak!
        cleaned = _ANY_SILENT_RE.sub("", stripped).strip()
        if strip_leaky_silent or not cleaned:
            return SilenceStatus.LEAKY_SILENT, "", False, 0
        return SilenceStatus.LEAKY_SILENT, cleaned, False, approx_token_count(cleaned)

    toks = gen_tokens if gen_tokens is not None else approx_token_count(stripped)
    return SilenceStatus.ACTIVE_SPEECH, stripped, True, max(1, toks)


def detect_premature_guess(raw_text: str, oracle_has_evidence: bool) -> bool:
    """Deterministic premature-guess detector on non-evidence shards."""
    if oracle_has_evidence:
        return False
    status, _, _, _ = parse_agent_message(raw_text)
    if status == SilenceStatus.STRICT_SILENT:
        return False
    return bool(_PREMATURE_GUESS_RE.search(raw_text))


def extract_final_answer(raw_text: str) -> tuple[str, bool]:
    """Deterministically extract final answer and strict tag compliance separately."""
    stripped = raw_text.strip()
    if not stripped:
        return "", False

    match = _ANSWER_TAG_RE.search(stripped)
    if match:
        ans = match.group(1).strip()
        return ans, bool(ans)

    trunc_match = _TRUNC_ANSWER_OPEN_RE.search(stripped)
    if trunc_match:
        # Handle truncated <ANSWER>... without closing tag honestly (strict_format_pass=False)
        return trunc_match.group(1).strip(), False

    line_match = _FINAL_ANSWER_LINE_RE.search(stripped)
    if line_match:
        return line_match.group(1).strip(), False

    # Fallback: last non-empty line, strictly marked strict_format_pass=False
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    return (lines[-1] if lines else ""), False


def build_board(
    messages: list[AgentMessage],
    *,
    round_idx: int = 0,
    top_k: int | None = None,
    score_fn: Callable[[AgentMessage], float] | None = None,
    token_counter: Callable[[str], int] = approx_token_count,
) -> BoardState:
    """Compile the shared board, stripping strictly silent agents to 0 bytes before prefill."""
    strict_silent = 0
    leaky_silent = 0
    candidates: list[AgentMessage] = []

    for msg in messages:
        if msg.silence_status == SilenceStatus.STRICT_SILENT:
            strict_silent += 1
            continue
        if msg.silence_status == SilenceStatus.LEAKY_SILENT:
            leaky_silent += 1
            if msg.board_text:
                candidates.append(msg)
            continue
        if msg.silence_status == SilenceStatus.ACTIVE_SPEECH and msg.board_text:
            candidates.append(msg)

    selected = candidates
    if top_k is not None and top_k >= 0 and len(candidates) > top_k:
        rank_fn = score_fn if score_fn is not None else (lambda m: -float(m.agent_idx))
        selected = sorted(candidates, key=rank_fn, reverse=True)[:top_k]
        selected.sort(key=lambda m: m.agent_idx)

    lines: list[str] = []
    evidence_tokens = 0
    speaker_indices: list[int] = []
    for msg in selected:
        entry = f"[Agent {msg.agent_idx}]: {msg.board_text}"
        lines.append(entry)
        speaker_indices.append(msg.agent_idx)
        if msg.oracle_has_evidence:
            evidence_tokens += token_counter(entry)

    rendered = "\n".join(lines) if lines else "[Board is empty — no agent posted evidence.]"
    board_tokens = 0 if not lines else token_counter(rendered)

    return BoardState(
        round_idx=round_idx,
        rendered_text=rendered,
        total_agents=len(messages),
        active_agents=len(selected),
        strict_silent_agents=strict_silent,
        leaky_silent_agents=leaky_silent,
        board_tokens=board_tokens,
        evidence_board_tokens=evidence_tokens,
        speaker_indices=speaker_indices,
    )


class HotShardAPCPromptBuilder:
    """Builds exact prefix-preserving chat turns so vLLM APC caches 100% of [System, Shard_k].

    Hardware Physics Invariant:
      For any agent k, `round2_continuation_messages[:2] == round1_messages` byte-for-byte.
      Thus `[System, Shard_k]` remains hot in vLLM's Radix/APC block cache across rounds,
      isolating the uncached Round-2 prefill strictly to `[Msg_k, Shared Board B, Final Directive]`.
    """

    @staticmethod
    def round1_messages(
        system_prompt: str,
        shard_text: str,
        question: str,
        round_directive: str,
        *,
        agent_idx: int,
        total_agents: int,
    ) -> list[dict[str, str]]:
        user_turn = (
            f"You are Agent {agent_idx} of {total_agents}.\n"
            f"### PRIVATE CONTEXT SHARD\n"
            f"{shard_text}\n\n"
            f"### QUESTION\n"
            f"{question}\n\n"
            f"### ROUND 1 INSTRUCTION\n"
            f"{round_directive}"
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_turn},
        ]

    @staticmethod
    def next_round_continuation_messages(
        prior_messages: list[dict[str, str]],
        own_prior_emission: str,
        board_text: str,
        round_directive: str,
        *,
        next_round_idx: int,
    ) -> list[dict[str, str]]:
        """Append multi-round continuation without mutating prior turns (preserves vLLM APC prefix)."""
        continuation_user = (
            f"### SHARED BOARD (AFTER ROUND {next_round_idx})\n"
            f"{board_text}\n\n"
            f"### ROUND {next_round_idx + 1} INSTRUCTION\n"
            f"{round_directive}"
        )
        return [
            *prior_messages,
            {"role": "assistant", "content": own_prior_emission},
            {"role": "user", "content": continuation_user},
        ]

    @staticmethod
    def answer_continuation_messages(
        prior_messages: list[dict[str, str]],
        own_last_emission: str,
        board_text: str,
        question: str,
        *,
        allow_unanswerable: bool = False,
    ) -> list[dict[str, str]]:
        """Append Round-2 final-answer turn preserving exact Round-1 [System, Shard_k] prefix."""
        unans_clause = (
            f" If the combined evidence does not support any answer, output `<ANSWER>{UNANSWERABLE_TOKEN}</ANSWER>`."
            if allow_unanswerable
            else ""
        )
        user_turn = (
            f"### SHARED BOARD FROM PEERS\n"
            f"{board_text}\n\n"
            f"### FINAL QUESTION\n"
            f"{question}\n\n"
            f"Combine your private shard and the shared board above. "
            f"Output ONLY the concise final answer wrapped in `<ANSWER>...</ANSWER>` tags.{unans_clause}"
        )
        return [
            *prior_messages,
            {"role": "assistant", "content": own_last_emission},
            {"role": "user", "content": user_turn},
        ]

    @staticmethod
    def one_reader_synthesizer_messages(
        system_prompt: str,
        board_text: str,
        question: str,
        *,
        allow_unanswerable: bool = False,
    ) -> list[dict[str, str]]:
        """Production 1-Reader Sparse Synthesizer layout (1 x |B| Round-2 prefill)."""
        unans_clause = (
            f" If the board contains no evidence supporting an answer, output `<ANSWER>{UNANSWERABLE_TOKEN}</ANSWER>`."
            if allow_unanswerable
            else ""
        )
        user_turn = (
            f"### SHARED BOARD FROM SPECIALIST SHARD AGENTS\n"
            f"{board_text}\n\n"
            f"### QUESTION\n"
            f"{question}\n\n"
            f"Synthesize the verified facts on the board and output ONLY the concise final answer "
            f"wrapped in `<ANSWER>...</ANSWER>` tags.{unans_clause}"
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_turn},
        ]
