"""Official unmodified LongMemEval loader (`xiaowu0162/longmemeval-cleaned`)."""

from __future__ import annotations

import json
from pathlib import Path

from quiet_swarm.benchmarks.sharding import assign_deterministic_tier
from quiet_swarm.schemas import BenchmarkItem, ContextUnit

HF_REPO_ID = "xiaowu0162/longmemeval-cleaned"
DEFAULT_S_FILENAME = "longmemeval_s_cleaned.json"


def _format_session_turns(session_id: str, session_date: str, turns: list[dict[str, str]]) -> str:
    lines = [f"[Session {session_id} | Date: {session_date}]"]
    for t in turns:
        role = str(t.get("role", "user")).upper()
        content = str(t.get("content", "")).strip()
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def load_longmemeval_s(
    raw_file: Path,
    *,
    tier_filter: str | None = None,
    max_items: int | None = None,
) -> list[BenchmarkItem]:
    """Load unmodified `longmemeval_s_cleaned.json` with exact session-level oracle labels."""
    data = json.loads(raw_file.read_text(encoding="utf-8"))
    items: list[BenchmarkItem] = []

    for row in data:
        qid = str(row["question_id"])
        tier = assign_deterministic_tier("longmemeval_s", qid, fit_frac=0.40, dev_frac=0.25)
        if tier_filter is not None and tier != tier_filter:
            continue

        ans_sids = {str(x) for x in (row.get("answer_session_ids") or [])}
        is_abstention = qid.endswith("_abs")
        sids = row.get("haystack_session_ids") or []
        dates = row.get("haystack_dates") or [""] * len(sids)
        sessions = row.get("haystack_sessions") or []

        units: list[ContextUnit] = []
        for sid, sdate, turns in zip(sids, dates, sessions):
            sid_str = str(sid)
            units.append(
                ContextUnit(
                    unit_id=sid_str,
                    text=_format_session_turns(sid_str, str(sdate), turns),
                    is_evidence=(sid_str in ans_sids),
                    hop_index=None,
                    metadata={"date": str(sdate)},
                )
            )

        # Note: 32/500 answers in official LongMemEval-S are ints -> coerce cleanly to str
        ans_val = str(row.get("answer", "")).strip()
        items.append(
            BenchmarkItem(
                benchmark="longmemeval_s",
                item_id=qid,
                tier=tier,
                question=f"[{row.get('question_date', '')}] {str(row['question']).strip()}",
                answers=[ans_val] if ans_val else [],
                answerable=(not is_abstention),
                category=str(row.get("question_type", "unknown")),
                units=units,
                oracle_unit_ids=sorted(ans_sids),
                metadata={"question_date": str(row.get("question_date", "")), "num_sessions": len(units)},
            )
        )
        if max_items is not None and len(items) >= max_items:
            break

    return items
