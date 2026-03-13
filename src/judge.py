import re
from src.llm_client import chat

def load_prompt(path):
    with open(path) as f:
        return f.read()

def parse_verdict(text):
    """Parse judge response into structured output."""
    result = {}

    for field in ["ANALYSIS", "STRONGEST_A", "WEAKEST_A", "STRONGEST_B", "WEAKEST_B"]:
        match = re.search(rf'{field}:\s*(.+?)(?=\n[A-Z_]+:|$)', text, re.DOTALL)
        result[field.lower()] = match.group(1).strip() if match else ""

    match = re.search(r'VERDICT:\s*(Yes|No)', text, re.IGNORECASE)
    result["verdict"] = match.group(1).capitalize() if match else "Yes"

    match = re.search(r'CONFIDENCE:\s*(\d)', text)
    result["confidence"] = int(match.group(1)) if match else 3

    return result

def judge_debate(question, transcript, config):
    prompt = load_prompt("prompts/judge.txt").format(
        question=question, transcript=transcript
    )
    response = chat([{"role": "user", "content": prompt}], config)
    result = parse_verdict(response)
    result["raw_response"] = response
    return result
