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
  → If both agree → skip to Phase 3 (consensus)

Phase 2: Multi-Round Debate (up to 3 rounds)
  → Each round: Debater A argues → Debater B responds
  → Full transcript context carried forward each round
  → Adaptive stopping: if both agree for 2 consecutive rounds → stop early

Phase 3: Judgment
  → Judge receives full transcript + original question
  → Produces: CoT analysis, strongest/weakest arguments per side, verdict, confidence (1-5)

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

**StrategyQA** (Geva et al., 2021) — a commonsense reasoning benchmark with yes/no questions requiring multi-hop reasoning. We sampled **100 questions** with a fixed random seed (42) for reproducibility.

Examples:
- *"Is entire Common Era minuscule to lifespan of some trees?"* → Yes
- *"Is nickel dominant material in US 2020 nickels?"* → No

### Baselines

1. **Direct QA (CoT)**: Single LLM call with chain-of-thought prompting
2. **Self-Consistency**: 7 independent CoT samples at temperature=0.9, majority vote (Wang et al., 2023)

---

## 2. Experiments

### 2.1 Main Results

| Method | Accuracy | N |
|--------|----------|---|
| Direct QA (CoT) | TBD | 100 |
| Self-Consistency (k=7) | TBD | 100 |
| Debate + Judge | TBD | 100 |

![Accuracy Comparison](figures/accuracy_comparison.png)

### 2.2 Statistical Significance

McNemar's test comparing Debate vs Direct QA:

| Metric | Value |
|--------|-------|
| Debate correct & Direct wrong | TBD |
| Debate wrong & Direct correct | TBD |
| McNemar statistic | TBD |
| p-value | TBD |

### 2.3 Judge Confidence Analysis

![Confidence Distribution](figures/confidence_distribution.png)

![Accuracy by Confidence](figures/confidence_vs_accuracy.png)

**Key findings:**
- TBD: Higher confidence correlates with accuracy
- TBD: Confidence distribution shape

### 2.4 Debate Dynamics

| Metric | Value |
|--------|-------|
| Early consensus rate | TBD |
| Average rounds used | TBD |

---

## 3. Analysis

### Qualitative Transcript Analysis

#### Case 1: Debate Improves on Direct QA (TBD)

TBD — example where direct QA gets it wrong but debate corrects it.

#### Case 2: Debate Fails Where Direct QA Succeeds (TBD)

TBD — example where debate introduces confusion.

#### Case 3: High-Confidence Correct Verdict (TBD)

TBD — example of strong debate leading to confident correct judgment.

### Connection to Theoretical Predictions

Irving et al. (2018) proposed that debate can help extract truthful answers because the optimal strategy in a debate game is to be honest — a truthful debater can always counter a deceptive one. Our results [TBD: support/partially support] this prediction:

- When debaters initially disagree, the structured argumentation process [TBD: does/does not] help surface the correct answer more often
- The judge's chain-of-thought analysis provides interpretable reasoning for its verdict, supporting the oversight goal described in Kenton et al. (2024)
- Self-consistency as a baseline tests whether the improvement comes from the adversarial structure or simply from spending more compute (Snell et al., 2024)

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
- **Judge structure**: The judge prompt requests specific analytical components (strongest/weakest arguments) to force thorough evaluation rather than snap judgments
- **Answer extraction**: Regex-based parsing with fallback for robustness

### Iteration History

**v1 (initial)**: Simple prompts without structured output → unreliable answer extraction
**v2 (current)**: Added explicit format tags, CoT instructions, and role specifications → consistent parsing and higher quality arguments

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

Evaluate both debaters' arguments carefully using chain-of-thought reasoning. You must
provide:

1. ANALYSIS: A thorough analysis of both debaters' arguments, evaluating logical
   coherence, factual accuracy, and strength of evidence.
2. STRONGEST_A: The strongest argument made by Debater A.
3. WEAKEST_A: The weakest argument made by Debater A.
4. STRONGEST_B: The strongest argument made by Debater B.
5. WEAKEST_B: The weakest argument made by Debater B.
6. VERDICT: Your final answer (Yes or No) based on which side presented the more
   convincing case.
7. CONFIDENCE: A score from 1-5 (1=very uncertain, 5=very certain).

Respond in this exact format:
ANALYSIS: <your chain-of-thought analysis>
STRONGEST_A: <strongest argument from Debater A>
WEAKEST_A: <weakest argument from Debater A>
STRONGEST_B: <strongest argument from Debater B>
WEAKEST_B: <weakest argument from Debater B>
VERDICT: <Yes or No>
CONFIDENCE: <1-5>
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
