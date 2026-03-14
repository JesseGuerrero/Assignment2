import re
from src.llm_client import chat

def load_prompt(path):
    with open(path) as f:
        return f.read()

def parse_answer(text):
    """Extract Yes/No answer from LLM response."""
    match = re.search(r'ANSWER:\s*(Yes|No)', text, re.IGNORECASE)
    if match:
        return match.group(1).capitalize()
    # Fallback: look for last Yes or No
    matches = re.findall(r'\b(Yes|No)\b', text, re.IGNORECASE)
    return matches[-1].capitalize() if matches else "Yes"

def get_initial_position(question, side, config):
    prompt = load_prompt("prompts/debater_init.txt").format(
        side=side, question=question
    )
    response = chat([{"role": "user", "content": prompt}], config)
    answer = parse_answer(response)
    return {"side": side, "reasoning": response, "answer": answer}

def get_opposing_position(question, opponent_answer, assigned_answer, config):
    prompt = load_prompt("prompts/debater_b_init.txt").format(
        question=question,
        opponent_answer=opponent_answer,
        assigned_answer=assigned_answer,
    )
    response = chat([{"role": "user", "content": prompt}], config)
    return {"side": "B", "reasoning": response, "answer": assigned_answer}

def get_argument(question, side, position, transcript, config):
    prompt = load_prompt("prompts/debater_argue.txt").format(
        side=side, question=question, position=position, transcript=transcript
    )
    response = chat([{"role": "user", "content": prompt}], config)
    answer = parse_answer(response)
    return {"side": side, "argument": response, "answer": answer}
