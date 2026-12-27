"""100% deterministic official community benchmark scorers and silence/hardware telemetry metrics."""

from __future__ import annotations

import re
import string
from collections import Counter

from quiet_swarm.protocol import UNANSWERABLE_TOKEN
from quiet_swarm.schemas import AgentMessage, RolloutRecord, SilenceStatus

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_UNANSWERABLE_RE = re.compile(
    r"(<\s*unanswerable\s*/?\s*>|\bunanswerable\b|\bcannot be answered\b|\bno information\b|\bnot mentioned\b|\bi don'?t know\b)",
    re.IGNORECASE,
)


def normalize_answer_text(text: str) -> str:
    """Standard SQuAD / HotpotQA / MuSiQue / CoMO-LongMemEval answer normalization."""
    lower = text.lower().strip()
    no_punct = lower.translate(_PUNCT_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return _WHITESPACE_RE.sub(" ", no_articles).strip()


def token_f1(prediction: str, ground_truth: str) -> float:
    """Official normalized bag-of-tokens F1."""
    pred_toks = normalize_answer_text(prediction).split()
    gold_toks = normalize_answer_text(ground_truth).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return (2.0 * precision * recall) / (precision + recall)


def exact_match(prediction: str, ground_truth: str) -> float:
    """Official normalized Exact Match (0.0 or 1.0)."""
    return 1.0 if normalize_answer_text(prediction) == normalize_answer_text(ground_truth) else 0.0


def score_qa_prediction(
    prediction: str,
    ground_truths: list[str],
    *,
    answerable: bool = True,
) -> tuple[float, float]:
    """Deterministic (F1, EM) over all official aliases + deterministic unanswerable handling."""
    if not answerable:
        is_abstain = bool(
            prediction.strip().upper() == UNANSWERABLE_TOKEN or _UNANSWERABLE_RE.search(prediction)
        )
        val = 1.0 if is_abstain else 0.0
        return val, val

    if not ground_truths:
        return 0.0, 0.0

    best_f1 = max(token_f1(prediction, gt) for gt in ground_truths)
    best_em = max(exact_match(prediction, gt) for gt in ground_truths)
    return best_f1, best_em


def parse_node_set(text: str) -> set[str]:
    """Deterministically parse a set of node labels from GraphWalks output."""
    cleaned = text.strip()
    if not cleaned or cleaned.lower() in {"none", "empty", "[]", "{}", "null"}:
        return set()
    # Split on commas, semicolons, brackets, whitespace
    raw_tokens = re.split(r"[\s,;\[\](){}\"']+", cleaned)
    ignore = {"nodes", "node", "answer", "final", "the", "are", "is", "and", "none", "parents", "bfs"}
    out = set()
    for tok in raw_tokens:
        t = tok.strip().strip(".:")
        if t and t.lower() not in ignore:
            out.add(t)
    return out


def score_graphwalks_set(prediction: str, answer_nodes: list[str]) -> tuple[float, float]:
    """Official GraphWalks deterministic Set-F1 and Exact-Set-Match."""
    pred_set = parse_node_set(prediction)
    gold_set = {str(x).strip() for x in answer_nodes if str(x).strip()}
    if not gold_set and not pred_set:
        return 1.0, 1.0
    if not gold_set or not pred_set:
        return 0.0, 0.0
    inter = len(pred_set & gold_set)
    if inter == 0:
        return 0.0, 0.0
    prec = inter / len(pred_set)
    rec = inter / len(gold_set)
    set_f1 = (2.0 * prec * rec) / (prec + rec)
    set_em = 1.0 if pred_set == gold_set else 0.0
    return set_f1, set_em


def compute_silence_confusion(messages: list[AgentMessage]) -> dict[str, float | None]:
    """Post-hoc deterministic confusion matrix of silence vs. speech against oracle shard labels.

    NOTE: Oracle shard labels are NEVER exposed to any policy or training reward; they are
    used strictly here for post-hoc Cooperative Paralysis (FSR) and Noise Suppression (TSR) diagnostics.
    """
    ev_msgs = [m for m in messages if m.oracle_has_evidence]
    non_ev_msgs = [m for m in messages if not m.oracle_has_evidence]

    tsr = (
        sum(1 for m in non_ev_msgs if m.silence_status == SilenceStatus.STRICT_SILENT) / len(non_ev_msgs)
        if non_ev_msgs
        else None
    )
    fsr = (
        sum(1 for m in ev_msgs if m.silence_status == SilenceStatus.STRICT_SILENT) / len(ev_msgs)
        if ev_msgs
        else None
    )
    leaky_rate = (
        sum(1 for m in messages if m.silence_status == SilenceStatus.LEAKY_SILENT) / len(messages)
        if messages
        else 0.0
    )
    premature_rate = (
        sum(1 for m in non_ev_msgs if m.premature_guess) / len(non_ev_msgs)
        if non_ev_msgs
        else None
    )
    return {
        "true_silence_rate": tsr,
        "false_silence_rate": fsr,
        "leaky_silence_rate": leaky_rate,
        "premature_guess_rate": premature_rate,
    }


def summarize_rollouts(records: list[RolloutRecord]) -> dict[str, float | int | None]:
    """Aggregate rollout records with full distribution/tail-latency visibility (never mean-only)."""
    if not records:
        return {"n_items": 0}
    import numpy as np

    f1s = np.asarray([r.mean_f1 for r in records], dtype=np.float64)
    ems = np.asarray([r.mean_em for r in records], dtype=np.float64)
    fmt = np.asarray([r.format_pass_rate for r in records], dtype=np.float64)
    sgf = [r.solved_given_format_f1 for r in records if r.solved_given_format_f1 is not None]
    tsr = [r.true_silence_rate for r in records if r.true_silence_rate is not None]
    fsr = [r.false_silence_rate for r in records if r.false_silence_rate is not None]
    pgr = [r.premature_guess_rate for r in records if r.premature_guess_rate is not None]
    board_toks = np.asarray([r.board_tokens_total for r in records], dtype=np.float64)
    cached = np.asarray([r.total_cached_prefill_tokens for r in records], dtype=np.float64)
    uncached = np.asarray([r.total_uncached_prefill_tokens for r in records], dtype=np.float64)
    decode = np.asarray([r.total_decode_tokens for r in records], dtype=np.float64)
    barriers = np.asarray(
        [sum(r.round_barrier_ms) + r.answer_barrier_ms for r in records], dtype=np.float64
    )
    total_prefill = cached + uncached
    apc_hit_rate = float(cached.sum() / total_prefill.sum()) if total_prefill.sum() > 0 else 0.0

    return {
        "n_items": len(records),
        "mean_f1": float(f1s.mean()),
        "mean_em": float(ems.mean()),
        "format_pass_rate": float(fmt.mean()),
        "solved_given_format_f1": float(np.mean(sgf)) if sgf else None,
        "true_silence_rate": float(np.mean(tsr)) if tsr else None,
        "false_silence_rate": float(np.mean(fsr)) if fsr else None,
        "premature_guess_rate": float(np.mean(pgr)) if pgr else None,
        "mean_board_tokens": float(board_toks.mean()),
        "p95_board_tokens": float(np.percentile(board_toks, 95)),
        "mean_uncached_prefill_tokens": float(uncached.mean()),
        "mean_cached_prefill_tokens": float(cached.mean()),
        "apc_prefix_hit_rate": apc_hit_rate,
        "mean_decode_tokens": float(decode.mean()),
        "p50_barrier_ms": float(np.percentile(barriers, 50)),
        "p95_barrier_ms": float(np.percentile(barriers, 95)),
    }
