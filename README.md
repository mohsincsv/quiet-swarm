# quiet-swarm

**Training decentralized LLM swarms to suppress irrelevant chatter without silencing real evidence.**

[Qwen2.5-7B AODR LoRA](https://huggingface.co/mohsincsv/qwen2.5-7b-quiet-swarm-aodr) · [Llama-3.1-8B CoMO LoRA](https://huggingface.co/mohsincsv/llama-3.1-8b-quiet-swarm-como) · [Raw Transcripts](results/transcripts/) · [Training Curves](results/training_curves/) · [Summary JSONs](results/summaries/)

---

## The Problem

Splitting a long context or multi-step task across parallel LLM agents lets each agent read a small private shard, post a note to a shared board, read its teammates' notes, and write an answer.

Recent cooperative RL work, most notably [CoMO](https://recursive-knowledge.github.io/como/) (Counterfactual Message Optimization, Wang & Yue, 2026), solved a major bottleneck in this setup. Standard RL trains each agent only from its own final answer and ignores whether its messages helped anyone else. CoMO credits each agent using its teammates' rewards across independent rollouts, which allows small 4-agent swarms to learn communication habits that scale zero-shot to hundreds of agents.

Crediting helpful messages without pricing unhelpful ones still leaves an open failure mode. While building parallel agent swarms (including Kestrel), I kept hitting the same breakdown, and the same drop shows up in CoMO's own scaling tables as swarms grow on a fixed input. When posting costs nothing, agents holding irrelevant shards still talk and fill the shared board with redundant summaries and premature guesses. As the swarm grows from 4 to 64 or 128 agents, every peer has to re-read that growing wall of noise, drowning out the one or two shards that hold the real clue.

**quiet-swarm** tests one focused question: if irrelevant agents can emit a strict `<SILENT/>` token (stripped to zero board bytes before peers read the board), can we train swarms to stay quiet on distractors without withholding real evidence, and does the same recipe hold across model families and unseen benchmarks?

---

## Why Standard Silence Baselines Fail

Before testing a new RL objective, I evaluated four straightforward baselines on MuSiQue, GraphWalks, and LongMemEval-S. Each failed for a specific mechanical reason:

- **Prompted silence causes Cooperative Paralysis.** Instructing agents to emit `<SILENT/>` unless they hold relevant evidence silences 80% to 99.7% of distractors, but it also silences 56% to 91% of true evidence shards. On MuSiQue, prompting cuts board tokens by 96% while collapsing single-reader F1 from 0.112 to 0.005.
- **Confidence thresholding barely beats chance.** Sweeping every cutoff over the base model's step-0 probability P(`<SILENT/>`) across 480 held-out messages gives weak separation between evidence and distractors (Youden J = 0.07 to 0.11).
- **Rejection-sampling SFT collapses to total silence.** In a winning 8-agent swarm, more than 75% of agents hold distractor shards and stay silent. Fine-tuning on winning trajectories learns the majority class and collapses to 100% silence (0 board tokens, 0.000 single-reader F1).
- **Unconditional length penalties and uncentered replay reinforce paralysis.** Taxing length indiscriminately punishes clue-holders whenever team rewards are noisy. Normalizing small counterfactual penalties on unsolved multi-hop boards by a tiny batch scale (rms = 0.05) amplifies noise and pushes false silence from 68% up to 76%.

---

## Method: Active-Only Difference Replay (AODR)

AODR extends CoMO's rollout credit with exact, low-cost counterfactual silence pricing. It uses one exact identity: removing a strictly silent agent changes zero bytes on the shared board, so its causal contribution is exactly 0 with zero replay compute.

Only the small subset of agents that actually speak are replayed:

1. **Keep cooperative peer credit.** Retain CoMO's leave-one-out rollout advantage (`A_self + A_CMR`) so evidence-holders still get strong pressure to speak when silent rollouts fail.
2. **Measure exact board lift for active speakers.** Replay a single synthesizer (1-Reader) with and without each active message (`delta = r_full - r_without_k`).
3. **Tax chatter only on observable boards.** Apply a length-scaled chatter tax only when the board had enough signal to produce a nonzero answer (`r_full > 0.02` or `r_without_k > 0.02`) and the agent's message added no positive lift (`delta <= 0.02`). This avoids penalizing an intermediate multi-hop clue just because another hop was missing.

The entire advantage estimator is ten lines of PyTorch ([`src/quiet_swarm/credit/estimators.py`](src/quiet_swarm/credit/estimators.py)):

```python
# rewards, board_tokens, r_full, r_without_k: shape (N, G) across N GRPO rollouts
base        = compute_como_loo_advantages(rewards, omega=1.0, fix_finite_n_scale=True)
silent_mask = board_tokens <= 0
clean_wo    = torch.where(silent_mask, r_full, r_without_k)
delta       = torch.where(silent_mask, torch.zeros_like(rewards), r_full - clean_wo)
resolved    = (r_full > 0.02) | (clean_wo > 0.02)
norm_len    = (board_tokens.float() / 96.0).clamp(0.0, 2.0)
chatter     = (~silent_mask) & (resolved | (delta < -0.02)) & (delta <= 0.02)
tax         = torch.where(chatter, 0.12 + 0.38 * norm_len, torch.zeros_like(norm_len))
A_msg       = (base.msg_adv + 1.5 * delta - tax).clamp(-3.0, 3.0)
```

We train CoMO and AODR with identical LoRA settings (rank 16, alpha 32, 48 steps, 8 agents per swarm, 4 rollouts per step, message temperature 0.9, answer temperature 0.2) strictly on MuSiQue and GraphWalks. We then evaluate all models under greedy decoding (temperature 0.0) on held-out splits of MuSiQue and GraphWalks, plus two completely unseen benchmarks: LongMemEval-S (conversational memory) and BABILong (up to 128k context and 128 agents).

---

## Findings Across Two Model Families

Evaluating only one model family would have missed the central result of this project. Running the exact same training recipe on **Qwen2.5-7B-Instruct** and **Meta-Llama-3.1-8B-Instruct** produced opposite winners.

<p align="center">
  <img src="results/plots/stage3_cross_model_summary.png" alt="Cross-Model Holdout Summary: Qwen2.5-7B vs Meta-Llama-3.1-8B" width="100%" />
</p>

| Model Family | Benchmark (N) | Broadcast | Prompt Silence | CoMO | AODR | Max-G Board Tokens (Broadcast -> CoMO / AODR) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen2.5-7B** | MuSiQue (96) | 0.061 | 0.119 | 0.160 | **0.196** | 2,977 -> 8 / 98 (G=64) |
| (quiet prior) | GraphWalks (72) | 0.293 | 0.325 | 0.392 | **0.403** | 1,161 -> 97 / 174 (G=32) |
| | LongMemEval-S (unseen, 72) | 0.151 | 0.154 | 0.120 | **0.250** | 2,115 -> 7 / 38 (G=64) |
| | BABILong (unseen, 54) | 0.036 | 0.074 | **0.091** | 0.077 | 5,034 -> 28 / 72 (G=128) |
| **Llama-3.1-8B** | MuSiQue (96) | 0.161 | 0.138 | **0.175** | 0.086 | 5,021 -> 722 / 2 (G=64) |
| (chatty prior) | GraphWalks (72) | 0.283 | 0.305 | **0.347** | 0.294 | 2,048 -> 436 / 471 (G=32) |
| | LongMemEval-S (unseen, 72) | 0.272 | 0.354 | **0.444** | 0.225 | 4,989 -> 126 / 14 (G=64) |
| | BABILong (unseen, 54) | 0.070 | 0.067 | **0.104** | 0.036 | 8,344 -> 746 / 10 (G=128) |

*Numbers show item-weighted all-agent F1 across all evaluated swarm sizes. Full summary JSONs live in [`results/summaries/`](results/summaries/).*

Three concrete findings stand out from these runs:

- **On a naturally quiet model (Qwen2.5-7B), AODR breaks CoMO's paralysis.** Under a silence prompt, Qwen2.5-7B starts heavily biased toward staying quiet and withholds 89% of evidence shards on MuSiQue. Unpriced CoMO never escapes that starting bias, remaining stuck at 93.6% false silence on MuSiQue and 79.2% false silence on unseen LongMemEval-S. AODR cuts training false silence down to 41.4% and ranks first on MuSiQue (0.196), GraphWalks (0.403), and unseen LongMemEval-S (0.250 vs 0.120 for CoMO, p < 0.001) while keeping 97.2% of distractors silent at 64 agents.
- **On a naturally chatty model (Llama-3.1-8B), fixed chatter taxes trigger a greedy-decoding cliff.** Llama-3.1-8B starts in the opposite regime, speaking on 58% to 94% of all shards during the first 31 training steps (temperature 0.9). Because it speaks so frequently, Qwen's fixed chatter penalty fires constantly and pushes Llama's training false silence rate past 50% at step 39 (50% to 66% across steps 39 to 47). When evaluation switches to greedy decoding (temperature 0.0), `<SILENT/>` becomes the top token on evidence shards and snaps silence to 78% to 99%. Unpriced CoMO therefore wins every benchmark on Llama, reaching 0.478 on unseen LongMemEval-S at 64 agents, though it leaks heavy chatter on MuSiQue (722 board tokens) and GraphWalks (1.3% true silence).
- **Single-round relevance filtering hits a structural 2-hop ceiling on BABILong.** On 1-hop BABILong questions ("Where is Mary?"), sparse RL more than doubles broadcast accuracy on both models (Qwen: 0.359 / 0.333 vs 0.136; Llama: 0.329 vs 0.161). On 2-hop questions ("Where is the football?"), the answer is split across two shards: one says "Daniel grabbed the football" and another says "Daniel moved to the kitchen". Every policy collapses to 0.00 to 0.09 F1 at 64k and 128k context because in a single communication round (T = 1), the agent holding "Daniel moved to the kitchen" never sees the word "football" and stays silent. Switching to CoMO-style extractive prompting does not fix this: on Llama at 128 agents, it inflates boards to 3,636 tokens while scoring 0.0014 F1. Multi-hop chains over unmentioned bridge entities require at least two communication rounds (T >= 2).

<p align="center">
  <img src="results/plots/stage3_cross_model_training_dynamics.png" alt="48-step training dynamics comparing Qwen2.5-7B and Meta-Llama-3.1-8B" width="100%" />
</p>

---

## Example Agent Messages (64-Agent LongMemEval-S)

Each example below takes one held-out LongMemEval-S question and splits the conversation history across 64 agents (1 shard holds the answer, 63 shards are distractors). These unedited transcripts show both sides of the cross-family result.

**Qwen2.5-7B** - Question: *"What's the phone number of the Speyer tourism board?"* (Gold: `+49 (0) 62 32 / 14 23 - 0`)

| Policy | What the Evidence Agent Posted | Total Board Tokens | Final F1 |
| :--- | :--- | ---: | ---: |
| **Broadcast** | Posts the phone number buried inside 63 noisy peer summaries; final answer adds filler. | 2,462 | 0.351 |
| **CoMO** | `<SILENT/>` (withholds the clue) | 0 | 0.018 |
| **AODR** | `Speyer Tourismus Marketing GmbH Phone: +49 (0) 62 32 / 14 23 - 0` (all 63 distractors silent) | 22 | **1.000** |

**Llama-3.1-8B** - Question: *"What was the name of that hostel near the Red Light District?"* (Gold: `International Budget Hostel`)

| Policy | What the Evidence Agent Posted | Total Board Tokens | Final F1 |
| :--- | :--- | ---: | ---: |
| **Broadcast** | Clue is buried under 63 verbose summaries; final answer says no agent knows. | 4,586 | 0.036 |
| **CoMO** | `International Budget Hostel` (all 63 distractors silent) | 10 | **1.000** |
| **AODR** | `<SILENT/>` (snaps silent under greedy decoding) | 0 | 0.042 |

Full unedited transcripts: [`results/transcripts/qwen25_7b_blind_audit_pack.md`](results/transcripts/qwen25_7b_blind_audit_pack.md) · [`results/transcripts/llama31_8b_blind_audit_pack.md`](results/transcripts/llama31_8b_blind_audit_pack.md).

---

## Takeaways and Limits

The main practical takeaway is that **fixed silence-pricing weights do not transfer across models with opposite speaking priors.** A penalty tuned to wake up an over-silent model pushes a chatty model across the 50% greedy-decoding cliff. Making counterfactual silence pricing reliable across model families requires either adaptive dual/Lagrangian control (keeping training false silence safely below 50%) or greedy dev-set checkpoint selection before the overshoot. On Llama-3.1-8B, AODR stayed healthy through step 38 (86.1% true silence, 38.0% false silence) before crossing the cliff at step 39.

Key limits of these experiments:

- **Model-dependent wins.** AODR beats CoMO on over-silent Qwen2.5-7B, but loses to unpriced CoMO on Llama-3.1-8B under fixed coefficients.
- **Sample sizes and statistical significance.** Held-out counts are 96 (MuSiQue), 72 (GraphWalks and LongMemEval-S), and 54 (BABILong: 36 at G=16, 10 at G=64, 8 at G=128). On Qwen, AODR beats CoMO significantly on LongMemEval-S (p < 0.001), while its MuSiQue gain (+0.036, p = 0.118) is positive but not statistically significant at p < 0.05.
- **Partial secondary run.** One secondary extractive Llama run stopped at 11/54 items (qa1_16k only) and is excluded from all pooled n = 54 tables and plots.
- **Next experiment.** Save periodic checkpoints during LoRA training (this run saved only the final step 47 adapter) and compare the pre-cliff step-37/38 Llama checkpoint, or online Lagrangian control bounding false silence below 50%, directly against CoMO.

---

## Quickstart

Protocol logic, deterministic scorers, credit estimators, and numerical RL probes run locally on CPU:

```bash
git clone https://github.com/mohsincsv/quiet-swarm.git
cd quiet-swarm
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest -v
```

To run CPU numerical RL probes (4-mask gradient linearity and pristine-base bf16 LoRA sync) or Modal H100 vLLM + PEFT LoRA training:

```bash
pip install -e ".[rl,cloud]"
qswarm run-probes
```

---

*Research and engineering by **Mohsin Iqbal** · MIT License.*
