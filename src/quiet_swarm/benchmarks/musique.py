"""Official unmodified MuSiQue loader (`bdsaglam/musique`) with hop-level oracle shard labels."""

from __future__ import annotations

import json
from pathlib import Path

from quiet_swarm.benchmarks.sharding import assign_deterministic_tier
from quiet_swarm.schemas import BenchmarkItem, ContextUnit

HF_REPO_ID = "bdsaglam/musique"
TRAIN_FILENAME = "musique_ans_v1.0_train.jsonl"
DEV_FULL_FILENAME = "musique_full_v1.0_dev.jsonl"


def _parse_musique_row(row: dict, tier: str) -> BenchmarkItem:
    item_id = str(row["id"])
    # Map paragraph idx -> hop_index from official question_decomposition
    hop_map: dict[int, int] = {}
    decomp = row.get("question_decomposition") or []
    for hop_i, step in enumerate(decomp):
        p_idx = step.get("paragraph_support_idx")
        if p_idx is not None:
            hop_map[int(p_idx)] = hop_i

    units: list[ContextUnit] = []
    oracle_ids: list[str] = []
    for p in row.get("paragraphs") or []:
        p_idx = int(p["idx"])
        uid = f"{item_id}__p{p_idx}"
        is_sup = bool(p.get("is_supporting", False))
        title = str(p.get("title", "")).strip()
        body = str(p.get("paragraph_text", "")).strip()
        if is_sup:
            oracle_ids.append(uid)
        units.append(
            ContextUnit(
                unit_id=uid,
                text=f"Title: {title}\n{body}",
                is_evidence=is_sup,
                hop_index=hop_map.get(p_idx) if is_sup else None,
                metadata={"title": title, "orig_idx": p_idx},
            )
        )

    answers = [str(row.get("answer", "")).strip()]
    for alias in row.get("answer_aliases") or []:
        s = str(alias).strip()
        if s and s not in answers:
            answers.append(s)
    answers = [a for a in answers if a]

    hop_cat = item_id.split("__")[0] if "__" in item_id else f"{len(decomp)}hop"
    answerable = bool(row.get("answerable", True))
    if not answerable:
        hop_cat = f"{hop_cat}_unanswerable"

    return BenchmarkItem(
        benchmark="musique",
        item_id=item_id,
        tier=tier,
        question=str(row["question"]).strip(),
        answers=answers,
        answerable=answerable,
        category=hop_cat,
        units=units,
        oracle_unit_ids=oracle_ids,
        metadata={"num_hops": len(decomp)},
    )


def load_musique_split(
    raw_file: Path,
    *,
    source_split: str,  # "train" -> tier1_fit | "dev" -> 50/50 tier2_dev vs tier3_holdout
    tier_filter: str | None = None,
    max_items: int | None = None,
) -> list[BenchmarkItem]:
    """Load unmodified MuSiQue JSONL with strict train vs dev/holdout isolation."""
    items: list[BenchmarkItem] = []
    with raw_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            item_id = str(row["id"])
            if source_split == "train":
                tier = "tier1_fit"
            elif source_split == "dev":
                # 50/50 deterministic split of official dev into outer-loop tier2_dev vs blind tier3_holdout
                tier = assign_deterministic_tier("musique_dev", item_id, fit_frac=0.0, dev_frac=0.50)
            else:
                raise ValueError(f"Unknown source_split '{source_split}'")

            if tier_filter is not None and tier != tier_filter:
                continue

            items.append(_parse_musique_row(row, tier))
            if max_items is not None and len(items) >= max_items:
                break

    return items
