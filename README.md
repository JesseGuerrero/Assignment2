# LLM Debate + Judge Pipeline

A multi-agent debate system where two LLM debaters argue opposing sides of yes/no questions, and a third LLM judge renders a verdict. Built for StrategyQA commonsense reasoning tasks.

## Architecture

```
Question → Debater A (initial position)
         → Debater B (initial position)
         → Multi-round debate (3 rounds, adaptive stopping)
         → Judge (structured verdict with CoT analysis)
         → Evaluation vs ground truth
```

## Setup

```bash
pip install -r requirements.txt
```

## Configuration

Edit `config.yaml` to set your LLM endpoint, model, and experiment parameters:

```yaml
llm:
  api_url: "http://your-api-endpoint/v1"
  api_key: "your-key"
  model: "your-model"
  temperature: 0.7
  max_tokens: 1024

debate:
  num_rounds: 3
  early_stop_consecutive: 2

experiment:
  dataset: "strategyqa"
  num_questions: 150
  seed: 42
```

## Run Experiments

```bash
# Run full experiment (all baselines + debate)
python run_experiment.py

# Generate evaluation figures
python -m src.evaluate
```

## Web UI

```bash
python web/app.py
# Open http://localhost:5000
```

## Project Structure

```
├── config.yaml          # All hyperparameters
├── prompts/             # Editable prompt templates
│   ├── debater_init.txt
│   ├── debater_argue.txt
│   ├── judge.txt
│   └── direct_qa.txt
├── src/
│   ├── llm_client.py    # LLM API wrapper
│   ├── dataset.py       # StrategyQA loader
│   ├── debater.py       # Debater agents
│   ├── judge.py         # Judge agent
│   ├── orchestrator.py  # Debate pipeline
│   ├── baselines.py     # Direct QA + Self-Consistency
│   └── evaluate.py      # Evaluation & figures
├── web/
│   ├── app.py           # Flask web UI
│   ├── templates/
│   └── static/
├── run_experiment.py    # Main experiment runner
└── logs/                # JSON debate transcripts
```

## Methods

- **Direct QA**: Single LLM with chain-of-thought prompting
- **Self-Consistency**: 7 CoT samples with majority vote
- **Debate + Judge**: Two debaters (3 rounds) + judge with structured evaluation

## Tools Used

Code was developed with assistance from Claude Code (Anthropic). All experimental design, analysis, and writing is original.
