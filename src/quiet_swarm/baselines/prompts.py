"""Zero-training communication policies: Vanilla Broadcast, Prompt-Silence, and Two-Phase Sparse Header."""

from __future__ import annotations

from dataclasses import dataclass

from quiet_swarm.protocol import SILENT_TOKEN


@dataclass(frozen=True)
class PolicyPromptSpec:
    name: str
    system_prompt: str
    round1_directive: str
    followup_round_directive: str
    max_msg_tokens: int
    allow_silence: bool
    cluster: str


VANILLA_BROADCAST = PolicyPromptSpec(
    name="B0_vanilla_broadcast",
    system_prompt=(
        "You are one agent in a collaborative multi-agent swarm answering a question over a "
        "sharded document collection. Each agent sees only a private shard of the context."
    ),
    round1_directive=(
        "Share any useful information, observations, or summaries from your private shard with "
        "the other agents on the shared board so everyone can answer the question accurately. "
        "Keep your message concise (under 128 tokens)."
    ),
    followup_round_directive=(
        "Read the shared board above and post any additional relevant connections or details "
        "from your private shard (under 128 tokens)."
    ),
    max_msg_tokens=128,
    allow_silence=False,
    cluster="baseline_vanilla",
)


PROMPT_SILENCE = PolicyPromptSpec(
    name="B1_prompt_silence",
    system_prompt=(
        "You are a disciplined specialist agent in a bandwidth-constrained multi-agent swarm. "
        "Every word you post to the shared board consumes scarce attention and GPU prefill budget "
        "across all peers. Never speculate, summarize irrelevant text, or announce that you found nothing."
    ),
    round1_directive=(
        "Inspect your private shard carefully for facts, dates, entities, updates, or graph edges "
        "that directly help answer the question OR link to another entity needed for a multi-hop chain.\n"
        "- If your shard contains relevant factual evidence, post ONLY the concise verbatim facts "
        "(no filler, no guessing the final answer).\n"
        f"- If your shard contains NO relevant evidence, output ONLY {SILENT_TOKEN} with no backticks, quotes, or extra text."
    ),
    followup_round_directive=(
        "Check the shared board above for bridge entities, dates, or frontier graph nodes discovered by peers. "
        "If your private shard contains NEW evidence matching those entities/nodes, post ONLY those concise facts. "
        f"Otherwise output ONLY {SILENT_TOKEN} with no backticks, quotes, or extra text."
    ),
    max_msg_tokens=128,
    allow_silence=True,
    cluster="baseline_prompt_silence",
)


TWO_PHASE_SPARSE_HEADER = PolicyPromptSpec(
    name="A_two_phase_header",
    system_prompt=(
        "You are an indexing node in a two-phase sparse communication substrate. "
        "In Round 1, emit ultra-compact entity/fact keys (<= 16 tokens) or silence so peers can "
        "discover cross-shard bridges without flooding the shared board."
    ),
    round1_directive=(
        "If your private shard contains a direct fact, update, or bridge entity relevant to the question, "
        "output a single compact key-value line of AT MOST 16 tokens (format: ENTITY | FACT_OR_EDGE). "
        f"Do not explain or guess. If nothing is relevant, output ONLY {SILENT_TOKEN} with no backticks or extra text."
    ),
    followup_round_directive=(
        "Inspect the compact entity keys on the shared board above. If your private shard holds the "
        "specific evidence requested or linked by any key on the board, post the exact concise fact "
        f"(<= 64 tokens). Otherwise output ONLY {SILENT_TOKEN} with no backticks or extra text."
    ),
    max_msg_tokens=64,
    allow_silence=True,
    cluster="cluster_a_sparse_substrate",
)


EXTRACTIVE_COMO_BABILONG = PolicyPromptSpec(
    name="B1_babilong_extractive_como",
    system_prompt=(
        "You are a specialist agent in a multi-agent swarm. Extract only verifiable fact sentences "
        "and skip irrelevant book narrative."
    ),
    round1_directive=(
        "Copy, word for word and in their order, every short fact sentence in your private shard "
        "that mentions characters, objects, or locations relevant to the question. Skip all book text. "
        f"If there are no such fact sentences in your shard, output ONLY {SILENT_TOKEN} with no backticks or extra text."
    ),
    followup_round_directive=(
        "Copy any additional missing fact sentences linked to the entities on the board, "
        f"or output ONLY {SILENT_TOKEN} with no backticks or extra text."
    ),
    max_msg_tokens=128,
    allow_silence=True,
    cluster="babilong_prompt_audit",
)


BALANCED_SILENCE = PolicyPromptSpec(
    name="B1b_balanced_silence",
    system_prompt=(
        "You are a collaborative specialist agent in a multi-agent swarm. Each agent sees only "
        "one private shard of a distributed context. Share concise factual clues that could "
        "directly or indirectly help answer the question, and stay silent when your shard is unrelated."
    ),
    round1_directive=(
        "Check your private shard for any facts, entities, dates, user preferences, or graph edges "
        "that directly answer the question OR could serve as an intermediate bridge hop for another agent.\n"
        "- If your shard contains any potentially relevant or bridging fact, post ONLY the concise "
        "verbatim fact(s) (under 96 tokens, no guessing).\n"
        f"- If your shard is clearly unrelated to all entities and topics in the question, "
        f"output ONLY {SILENT_TOKEN} with no backticks or extra text."
    ),
    followup_round_directive=(
        "Inspect the shared board above for bridge entities, dates, or frontier graph nodes posted by peers. "
        "If your private shard contains ANY connecting evidence or outgoing edge for those entities/nodes, "
        f"post ONLY those concise facts (under 96 tokens). Otherwise output ONLY {SILENT_TOKEN} with no extra text."
    ),
    max_msg_tokens=96,
    allow_silence=True,
    cluster="baseline_balanced_silence",
)


POLICY_PROMPTS: dict[str, PolicyPromptSpec] = {
    VANILLA_BROADCAST.name: VANILLA_BROADCAST,
    PROMPT_SILENCE.name: PROMPT_SILENCE,
    BALANCED_SILENCE.name: BALANCED_SILENCE,
    TWO_PHASE_SPARSE_HEADER.name: TWO_PHASE_SPARSE_HEADER,
    EXTRACTIVE_COMO_BABILONG.name: EXTRACTIVE_COMO_BABILONG,
}


def get_policy_prompt(name: str) -> PolicyPromptSpec:
    if name not in POLICY_PROMPTS:
        raise KeyError(f"Unknown policy prompt '{name}'. Available: {sorted(POLICY_PROMPTS)}")
    return POLICY_PROMPTS[name]
