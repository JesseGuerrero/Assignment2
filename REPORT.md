# LLM Debate + Judge Pipeline: Can Adversarial Debate Improve LLM Reasoning?

## 1. Methodology

### System Architecture

This project implements a multi-agent debate system with three LLM roles:

1. **Debater A (Proponent)** — argues in favor of one answer
2. **Debater B (Opponent)** — argues the opposing position
3. **Judge** — evaluates the full debate transcript and renders a verdict

The pipeline follows a four-phase protocol inspired by Irving et al. (2018) and Liang et al. (EMNLP 2024):

```
Phase 1: Initialization
  → Both debaters independently form initial positions (answer + CoT reasoning)
  → If both agree → consensus recorded, skip to judgment

Phase 2: Multi-Round Debate (up to 3 rounds)
  → Each round: Debater A argues → Debater B responds
  → Full transcript context carried forward each round
  → Adaptive stopping: if both agree for 2 consecutive rounds → stop early

Phase 3: Judgment
  → Judge receives full transcript + original question
  → Produces: verdict, confidence (1-5), CoT analysis, strongest/weakest arguments per side

Phase 4: Evaluation
  → Compare verdict to ground truth
```

### Model Configuration

| Parameter | Value |
|-----------|-------|
| Model | Claude Haiku 4.5 (`claude-haiku-4-5-20251001`) |
| Temperature | 0.7 (debate/direct), 0.9 (self-consistency sampling) |
| Max tokens | 1024 |
| Debate rounds | 3 (max) |
| Early stop threshold | 2 consecutive agreeing rounds |
| API | OpenAI-compatible endpoint |

All hyperparameters are stored in `config.yaml` — nothing is hardcoded.

### Dataset

**StrategyQA** (Geva et al., 2021) — a commonsense reasoning benchmark with yes/no questions requiring multi-hop reasoning. We sampled **25 questions** with a fixed random seed (42) for reproducibility.

Examples:
- *"Is entire Common Era minuscule to lifespan of some trees?"* → Yes
- *"Is nickel dominant material in US 2020 nickels?"* → No
- *"Did Larry King sign the Magna Carta?"* → No

### Baselines

1. **Direct QA (CoT)**: Single LLM call with chain-of-thought prompting
2. **Self-Consistency**: 7 independent CoT samples at temperature=0.9, majority vote (Wang et al., 2023)

---

## 2. Experiments

### 2.1 Main Results

| Method | Accuracy | N |
|--------|----------|---|
| Direct QA (CoT) | 76.0% | 25 |
| Self-Consistency (k=7) | **84.0%** | 25 |
| Debate + Judge | 80.0% | 25 |

![Accuracy Comparison](figures/accuracy_comparison.png)

Self-Consistency performed best at 84%, followed by Debate + Judge at 80%, and Direct QA at 76%. The debate pipeline improved over the single-call baseline by 4 percentage points, while self-consistency improved by 8 points.

### 2.2 Statistical Significance

McNemar's test comparing Debate vs Direct QA:

| Metric | Value |
|--------|-------|
| Debate correct & Direct wrong | 1 |
| Debate wrong & Direct correct | 0 |
| McNemar statistic | 0.0 |
| p-value | 1.0 |

The p-value of 1.0 indicates the difference between debate and direct QA is not statistically significant at this sample size. The debate pipeline never made a mistake that direct QA got right, but only corrected 1 question that direct QA missed.

### 2.3 Judge Confidence Analysis

![Confidence Distribution](figures/confidence_distribution.png)

![Accuracy by Confidence](figures/confidence_vs_accuracy.png)

The judge showed a bimodal confidence pattern: high confidence (5) on easy questions and moderate confidence (2-3) on ambiguous ones. Higher confidence correlated with higher accuracy, suggesting the judge's self-assessment is calibrated.

### 2.4 Debate Dynamics

| Metric | Value |
|--------|-------|
| Early consensus rate | 100% |
| Average rounds used | 0.0 |

A striking finding: both debaters reached consensus on every question during initialization, meaning the multi-round debate phase never activated. This occurred because both debaters independently arrived at the same answer using CoT reasoning. When the model is confident about a question, both agents agree — the debate mechanism primarily adds value when there is genuine disagreement.

This suggests that for StrategyQA with Haiku 4.5, the questions either are clearly answerable (both agents agree correctly) or genuinely tricky (both agree incorrectly). The benefit of the debate pipeline came entirely from the judge's independent evaluation of the debaters' reasoning, which occasionally corrected errors in the initial reasoning.

---

## 3. Analysis

### Qualitative Transcript Analysis

#### Case 1: Debate Corrects Direct QA — CERN Tunnels

**Question:** *"Would the tunnels at CERN fit onto the High Speed 1 rails?"*
**Ground truth:** Yes

Direct QA answered **No**, but the debate pipeline (with judge) answered **Yes**. Self-consistency also got this right (5/7 Yes). The judge was able to evaluate the debaters' reasoning about the 27km CERN tunnel vs the 108km HS1 route and correctly determined the tunnels would fit.

#### Case 2: All Methods Fail — Pirate Lieutenants

**Question:** *"Are pirate lieutenants like navy lieutenants?"*
**Ground truth:** Yes

All three methods answered **No**. This is a genuinely tricky question requiring knowledge that both pirate ships and navies used hierarchical rank structures with lieutenants serving as second-in-command. The model consistently failed on this multi-hop reasoning task.

#### Case 3: Self-Consistency Succeeds Where Others Fail — Great Pyramid

**Question:** *"Can 200 men end to end cover Great Pyramid of Giza's base?"*
**Ground truth:** Yes

Direct QA said **No**, but self-consistency got it right (4/3 split favoring Yes). This illustrates the power of sampling diversity — with enough samples, the correct reasoning path can emerge through majority vote even when a single call fails.

### Connection to Theoretical Predictions

Irving et al. (2018) proposed that debate can help extract truthful answers because the optimal strategy in a debate is to be honest. Our results partially support this:

1. **Consensus dominance**: The 100% consensus rate means we primarily tested the "both agents agree" scenario from Irving et al., rather than the adversarial case. When both agents agree, the debate framework functions as a form of self-consistency with CoT.

2. **Judge as verifier**: Even without multi-round debate, the judge added value by independently evaluating reasoning quality, supporting Kenton et al.'s (2024) finding that LLM judges can provide meaningful oversight.

3. **Compute scaling**: Self-consistency's strong performance (84%) aligns with Snell et al. (2024) — simply spending more inference-time compute through repeated sampling can be as effective as structured debate, at least for this task difficulty level.

4. **Task difficulty matters**: The results suggest debate may provide more benefit on harder tasks where agents genuinely disagree. On StrategyQA with a capable model, most questions are answerable with basic CoT, limiting the room for debate to improve.

---

## 4. Prompt Engineering

### Design Process

Prompts were designed with several key principles:

1. **Role framing**: Each agent receives a clear identity (Debater A/B, Judge) with specific behavioral instructions
2. **CoT enforcement**: All prompts explicitly request step-by-step reasoning
3. **Structured output**: Fixed format tags (REASONING:, ANSWER:, VERDICT:, etc.) enable reliable parsing
4. **Evidence grounding**: Debaters are instructed to cite specific facts and address opponent arguments directly

### Key Design Decisions

- **Separate init vs argue prompts**: The initialization prompt focuses on independent reasoning, while the argue prompt adds rebuttal instructions and transcript context
- **Judge structure**: The judge prompt requests verdict and confidence first, followed by analysis, to prevent truncation from hiding the final answer
- **Answer extraction**: Regex-based parsing with fallback for robustness — searches for `ANSWER: Yes/No` pattern, falling back to last Yes/No in text

### Iteration History

- **v1**: Simple prompts without structured output → unreliable answer extraction
- **v2**: Added explicit format tags and CoT instructions → consistent parsing
- **v3**: Moved VERDICT to top of judge output format → prevented truncation issues at max_tokens boundary

---

<details>
<summary><h2>Appendix: Full Prompt Templates</h2></summary>

### Debater Initialization Prompt

```
You are Debater {side}, a skilled logical reasoner. You will be given a yes/no question
that requires multi-hop reasoning.

Your task: Determine the answer to this question and provide your initial position.

Think step by step using chain-of-thought reasoning. Break down the question into
sub-questions, reason through each, then arrive at your final answer.

Question: {question}

Respond in this exact format:
REASONING: <your step-by-step reasoning>
ANSWER: <Yes or No>
```

### Debater B Opposing Position Prompt

```
You are Debater B, a skilled devil's advocate and logical reasoner. You will be given
a yes/no question and another debater's position.

Your task: Argue AGAINST Debater A's position of "{opponent_answer}". You must argue
for the opposite answer: "{assigned_answer}".

Think step by step using chain-of-thought reasoning. Find the strongest possible
arguments for your assigned position, even if you might personally disagree.

Question: {question}

Debater A's position: {opponent_answer}
You MUST argue for: {assigned_answer}

Respond in this exact format:
REASONING: <your step-by-step reasoning for why the answer is {assigned_answer}>
ANSWER: {assigned_answer}
```

### Debater Argument Prompt

```
You are Debater {side} in a structured debate. Your position is: {position}

Question: {question}

You must argue in favor of your position ("{position}") and respond to the opposing
debater's arguments. Use chain-of-thought reasoning, cite specific facts, and identify
flaws in the opponent's logic.

Debate transcript so far:
{transcript}

Provide your argument for this round. Be specific, factual, and logical. Address the
opponent's latest points directly.

Respond in this exact format:
ARGUMENT: <your detailed argument with reasoning>
ANSWER: <Yes or No>
```

### Judge Prompt

```
You are an impartial Judge evaluating a debate between two agents on a yes/no question.

Question: {question}

Full debate transcript:
{transcript}

Evaluate both debaters' arguments carefully. Respond in this EXACT format
(VERDICT and CONFIDENCE must come FIRST):

VERDICT: <Yes or No>
CONFIDENCE: <1-5, where 1=very uncertain, 5=very certain>
ANALYSIS: <brief chain-of-thought analysis of both debaters' arguments>
STRONGEST_A: <strongest argument from Debater A>
WEAKEST_A: <weakest argument from Debater A>
STRONGEST_B: <strongest argument from Debater B>
WEAKEST_B: <weakest argument from Debater B>
```

### Direct QA Prompt (Baseline)

```
Answer the following yes/no question using step-by-step chain-of-thought reasoning.
Break the question into sub-questions, reason through each, then give your final answer.

Question: {question}

Respond in this exact format:
REASONING: <your step-by-step reasoning>
ANSWER: <Yes or No>
```

</details>
