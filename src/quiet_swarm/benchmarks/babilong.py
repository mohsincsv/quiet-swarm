"""Loader for the BABILong benchmark (`RMT-team/babilong`), reserved for zero-shot evaluation."""

from __future__ import annotations

import json
import re
from pathlib import Path

from quiet_swarm.schemas import BenchmarkItem, ContextUnit

HF_REPO_ID = "RMT-team/babilong"

# Matches canonical bAbI fact sentences for post-hoc oracle shard labeling only.
_BABI_FACT_RE = re.compile(
    r"\b(?:Mary|John|Sandra|Daniel)\s+"
    r"(?:went back to|journeyed to|moved to|travelled to|went to|picked up|grabbed|got|took|dropped|discarded|put down|left)\b[^.!?\n]*[.!?]",
    re.IGNORECASE,
)


def load_babilong_file(
    raw_file: Path,
    *,
    task_name: str,
    length_label: str,
    max_items: int | None = None,
) -> list[BenchmarkItem]:
    """Load an unmodified BABILong JSON split (`qa1/16k.json`, `qa2/64k.json`, etc.)."""
    rows = json.loads(raw_file.read_text(encoding="utf-8"))
    items: list[BenchmarkItem] = []

    for idx, row in enumerate(rows):
        context = str(row["input"])
        question = str(row["question"]).strip()
        target = str(row["target"]).strip()
        item_id = f"babilong_{task_name}_{length_label}_{idx:03d}"

        # Identify exact embedded bAbI fact sentences strictly for post-hoc TSR/FSR diagnostics
        fact_sentences = [m.group(0).strip() for m in _BABI_FACT_RE.finditer(context)]

        units = [
            ContextUnit(
                unit_id=f"{item_id}__doc",
                text=context,
                is_evidence=True,
                hop_index=None,
                metadata={"evidence_sentences": fact_sentences},
            )
        ]

        items.append(
            BenchmarkItem(
                benchmark="babilong",
                item_id=item_id,
                tier="tier3_zeroshot",
                question=question,
                answers=[target],
                answerable=True,
                category=f"{task_name}_{length_label}",
                units=units,
                oracle_unit_ids=[f"{item_id}__doc"],
                metadata={
                    "task": task_name,
                    "length_label": length_label,
                    "n_detected_babi_facts": len(fact_sentences),
                },
            )
        )
        if max_items is not None and len(items) >= max_items:
            break

    return items
