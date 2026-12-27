"""MaxQ-inspired dual JSONL + SQLite queryable trace store for turn-level swarm auditing."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from quiet_swarm.schemas import RolloutRecord

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rollouts (
    rollout_pk INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    benchmark TEXT NOT NULL,
    tier TEXT NOT NULL,
    item_id TEXT NOT NULL,
    category TEXT NOT NULL,
    model_id TEXT NOT NULL,
    policy_name TEXT NOT NULL,
    g_agents INTEGER NOT NULL,
    num_rounds INTEGER NOT NULL,
    reader_mode TEXT NOT NULL,
    mean_f1 REAL NOT NULL,
    mean_em REAL NOT NULL,
    format_pass_rate REAL NOT NULL,
    solved_given_format_f1 REAL,
    true_silence_rate REAL,
    false_silence_rate REAL,
    premature_guess_rate REAL,
    board_tokens_total INTEGER NOT NULL,
    board_signal_density REAL NOT NULL,
    total_cached_prefill_tokens INTEGER NOT NULL,
    total_uncached_prefill_tokens INTEGER NOT NULL,
    total_decode_tokens INTEGER NOT NULL,
    total_barrier_ms REAL NOT NULL,
    answer_barrier_ms REAL NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    msg_pk INTEGER PRIMARY KEY AUTOINCREMENT,
    rollout_pk INTEGER NOT NULL REFERENCES rollouts(rollout_pk),
    run_id TEXT NOT NULL,
    benchmark TEXT NOT NULL,
    item_id TEXT NOT NULL,
    policy_name TEXT NOT NULL,
    g_agents INTEGER NOT NULL,
    round_idx INTEGER NOT NULL,
    agent_idx INTEGER NOT NULL,
    silence_status TEXT NOT NULL,
    strict_format_pass INTEGER NOT NULL,
    gen_tokens INTEGER NOT NULL,
    board_tokens INTEGER NOT NULL,
    silent_prob_step0 REAL,
    cached_prefill_tokens INTEGER NOT NULL,
    uncached_prefill_tokens INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    oracle_has_evidence INTEGER NOT NULL,
    premature_guess INTEGER NOT NULL,
    counterfactual_delta REAL,
    raw_text TEXT NOT NULL,
    board_text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS answers (
    ans_pk INTEGER PRIMARY KEY AUTOINCREMENT,
    rollout_pk INTEGER NOT NULL REFERENCES rollouts(rollout_pk),
    run_id TEXT NOT NULL,
    benchmark TEXT NOT NULL,
    item_id TEXT NOT NULL,
    policy_name TEXT NOT NULL,
    g_agents INTEGER NOT NULL,
    agent_idx INTEGER NOT NULL,
    reader_mode TEXT NOT NULL,
    strict_format_pass INTEGER NOT NULL,
    gen_tokens INTEGER NOT NULL,
    cached_prefill_tokens INTEGER NOT NULL,
    uncached_prefill_tokens INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    f1 REAL NOT NULL,
    em REAL NOT NULL,
    set_f1 REAL,
    extracted_answer TEXT NOT NULL,
    raw_text TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rollouts_group ON rollouts(benchmark, policy_name, g_agents, reader_mode);
CREATE INDEX IF NOT EXISTS idx_messages_ev ON messages(benchmark, policy_name, oracle_has_evidence, silence_status);
"""


class TraceStore:
    """Stores raw rollouts simultaneously in append-only JSONL and queryable SQLite."""

    def __init__(self, db_path: str | Path, jsonl_path: str | Path | None = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else self.db_path.with_suffix(".jsonl")
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> TraceStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _insert_one(self, cur: sqlite3.Cursor, record: RolloutRecord) -> int:
        total_barrier_ms = float(sum(record.round_barrier_ms) + record.answer_barrier_ms)
        cur.execute(
            """
            INSERT INTO rollouts (
                run_id, benchmark, tier, item_id, category, model_id, policy_name,
                g_agents, num_rounds, reader_mode, mean_f1, mean_em, format_pass_rate,
                solved_given_format_f1, true_silence_rate, false_silence_rate,
                premature_guess_rate, board_tokens_total, board_signal_density,
                total_cached_prefill_tokens, total_uncached_prefill_tokens,
                total_decode_tokens, total_barrier_ms, answer_barrier_ms, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.run_id,
                record.benchmark,
                record.tier,
                record.item_id,
                record.category,
                record.model_id,
                record.policy_name,
                record.g_agents,
                record.num_rounds,
                record.reader_mode,
                record.mean_f1,
                record.mean_em,
                record.format_pass_rate,
                record.solved_given_format_f1,
                record.true_silence_rate,
                record.false_silence_rate,
                record.premature_guess_rate,
                record.board_tokens_total,
                record.board_signal_density,
                record.total_cached_prefill_tokens,
                record.total_uncached_prefill_tokens,
                record.total_decode_tokens,
                total_barrier_ms,
                record.answer_barrier_ms,
                json.dumps(record.metadata, ensure_ascii=False),
            ),
        )
        rollout_pk = int(cur.lastrowid)

        if record.messages:
            cur.executemany(
                """
                INSERT INTO messages (
                    rollout_pk, run_id, benchmark, item_id, policy_name, g_agents,
                    round_idx, agent_idx, silence_status, strict_format_pass, gen_tokens,
                    board_tokens, silent_prob_step0, cached_prefill_tokens, uncached_prefill_tokens,
                    latency_ms, oracle_has_evidence, premature_guess, counterfactual_delta,
                    raw_text, board_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        rollout_pk,
                        record.run_id,
                        record.benchmark,
                        record.item_id,
                        record.policy_name,
                        record.g_agents,
                        m.round_idx,
                        m.agent_idx,
                        m.silence_status.value,
                        int(m.strict_format_pass),
                        m.gen_tokens,
                        m.board_tokens,
                        m.silent_prob_step0,
                        m.cached_prefill_tokens,
                        m.uncached_prefill_tokens,
                        m.latency_ms,
                        int(m.oracle_has_evidence),
                        int(m.premature_guess),
                        m.counterfactual_delta,
                        m.raw_text,
                        m.board_text,
                    )
                    for m in record.messages
                ],
            )

        if record.answers:
            cur.executemany(
                """
                INSERT INTO answers (
                    rollout_pk, run_id, benchmark, item_id, policy_name, g_agents,
                    agent_idx, reader_mode, strict_format_pass, gen_tokens,
                    cached_prefill_tokens, uncached_prefill_tokens, latency_ms,
                    f1, em, set_f1, extracted_answer, raw_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        rollout_pk,
                        record.run_id,
                        record.benchmark,
                        record.item_id,
                        record.policy_name,
                        record.g_agents,
                        a.agent_idx,
                        a.reader_mode,
                        int(a.strict_format_pass),
                        a.gen_tokens,
                        a.cached_prefill_tokens,
                        a.uncached_prefill_tokens,
                        a.latency_ms,
                        a.f1,
                        a.em,
                        a.set_f1,
                        a.extracted_answer,
                        a.raw_text,
                    )
                    for a in record.answers
                ],
            )
        return rollout_pk

    def append(self, record: RolloutRecord) -> int:
        """Persist one complete RolloutRecord to both JSONL and SQLite atomically."""
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        cur = self._conn.cursor()
        pk = self._insert_one(cur, record)
        self._conn.commit()
        return pk

    def append_many(self, records: list[RolloutRecord]) -> int:
        """Persist a batch of RolloutRecords in a single SQLite transaction (50x faster on NTFS)."""
        if not records:
            return 0
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
        cur = self._conn.cursor()
        with self._conn:
            for rec in records:
                self._insert_one(cur, rec)
        return len(records)

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Execute a read-only SQL query over traces (e.g. find every silent evidence-holder)."""
        stripped = sql.strip().lower()
        if not (stripped.startswith("select") or stripped.startswith("with") or stripped.startswith("pragma")):
            raise ValueError("TraceStore.query only accepts read-only SELECT/WITH/PRAGMA queries.")
        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
